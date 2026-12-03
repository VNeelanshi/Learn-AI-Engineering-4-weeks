# Shipping an AI Product: Observability, Eval Gates, Deployment, and Launch

A complete beginner's tutorial. No prior knowledge assumed. Every term is defined the first time it appears.

---

## Hour 1 — Add Observability

### The problem, from first principles

You have a working AI application. It runs, and you can see the final answers it gives. But once other people use it, you're flying blind: you don't know *what exactly* was sent to the model, *what came back*, *how long it took*, *how much it cost*, or *why* a particular answer was bad. You only ever saw the polished final output. When something goes wrong — and it will — you have nothing to look at.

**Observability** is the practice of deliberately recording enough information about what your system did internally so you can understand and explain its behavior after the fact. The name comes from engineering: a system is "observable" if you can figure out its internal state just by looking at recorded outputs. In practice it means emitting records — inputs, outputs, timings, costs — so nothing important is invisible.

Some grounding terms used throughout:
- An **LLM** (large language model) is a big AI system, like the one behind ChatGPT, that generates text one chunk at a time.
- A **prompt** is the text instruction you send the model.
- A **token** is a chunk of text, roughly ¾ of a word; providers (the companies hosting models) bill you per token, for both input and output.

### Why AI apps need observability more than ordinary software

Three properties make LLM apps uniquely opaque, and each is a reason to record:

**Non-determinism.** Ordinary code is deterministic — the same input gives the same output. LLMs aren't: the same prompt can produce different answers, because the model picks words with a controlled amount of randomness. A bug that appears 1 time in 20 is invisible unless you record every run, because you can't reproduce it on demand.

**Silent regression and drift.** A **regression** is something that worked now working worse. **Drift** is behavior slowly changing over time without a code change (often because the provider updated the model behind the same name). In normal software a failure throws a visible error; an LLM just returns *worse text*. Nothing crashes, so nothing alerts you — only recorded history reveals the decline.

**Semantic failure.** An LLM "fails" by being subtly wrong — a **hallucination** (a confident but false statement), a misread instruction — not by crashing. There's no stack trace. The only way to catch it is to look at the actual text.

### The core vocabulary: traces and spans

A **trace** is the complete recorded story of one request through your system, from the user's input to the final output, including every step in between. A **span** is one single step *inside* a trace. If a request retrieves a document, builds a prompt, and calls the model, each of those is a span, and together they form the trace. A trace is made of spans the way a chapter is made of paragraphs.

This distinction is the whole point: when an answer is bad, you want to know *which step* caused it, not just that the overall result was wrong.

> **Gotcha — record the intermediate steps, not just the final answer.** The most common mistake is logging only the output. When an answer is bad, the cause is usually upstream — a wrong retrieved document, a malformed prompt — not the model itself. Without the intermediate spans you'll blame the wrong component and waste hours.

### How you add it: instrumentation

**Instrumentation** means adding the code that emits observability records. The easy modern way uses a **decorator** — a marker placed directly above a function that adds behavior (here, recording a trace) without rewriting the function's body. You add a decorator to the function that does your AI work, set a few **environment variables** (configuration values kept outside your code — here, which account and project to send data to, authenticated by a secret **API key**), and each call is captured and shipped to an observability platform where you can search and inspect it.

You send data to a platform. The common choices are a **hosted service** (you use it as an online product; your trace data lives on the provider's servers) or an **open-source, self-hostable tool** (**open-source** = the code is public and free to run; **self-host** = you run it on your own servers so the data stays under your control). Either captures the same core things — traces, spans, timings, token cost. Pick one; the concepts transfer.

> **Gotcha — sensitive data lands in your traces verbatim.** Traces capture inputs and outputs exactly as they are. If your app handles personal or secret data, that data will be copied into the observability platform in plain view — a privacy problem created by your debugging tool. Decide what to record and use the platform's masking/redaction features before shipping.

> **Gotcha — API keys in environment variables, never in code.** The platform's key (and your model provider's key) must be loaded from environment variables, never pasted into source code or committed to **version control** (the system, like Git, that tracks your code history), where they'd be scraped and abused within minutes.

> **Gotcha — instrument the steps, especially for multi-step apps.** If your app has several steps (retrieval, multiple model calls, tool use), decorate each step so it becomes its own span nested under the request's trace. Tracing only the outermost function gives you one opaque blob and defeats the purpose.

### Hands-on exercise (Hour 1)

1. Choose an observability platform (a hosted service or a self-hostable open-source one) and create a project; copy its keys into **environment variables**.
2. Install its SDK and add the tracing **decorator** to the function that does your AI work.
3. Run your app a few times with different inputs, then open the platform's dashboard and inspect one **trace**: read the input, the output, the latency (time taken), and the token/cost figures.
4. If your app has multiple steps, decorate each so you can see the nested **spans**; confirm you can tell which step took the most time.
5. **Deliberately introduce a fault** (e.g., feed a bad input) and find, *from the trace alone*, where it went wrong — proving you can now debug by observation instead of guessing.

**Success looks like:** real traces visible in a dashboard, showing per-step timing and token cost, and the demonstrated ability to locate a fault by reading a trace.

### Interview questions (Hour 1)

**1. (Conceptual) What is observability and why do LLM apps need it more than ordinary software?**
Observability is deliberately recording a system's inputs, outputs, and internal steps so its behavior can be understood after the fact. LLM apps need it acutely because they're non-deterministic (same input, different output), they drift and regress silently without crashing, and their failures are semantic (a plausible wrong answer) rather than a visible error. Ordinary software announces failures; LLM apps quietly degrade, so you must record and inspect to notice.

**2. (Conceptual) Explain the difference between a trace and a span.**
A trace is the complete record of one request through the system, from input to final output. A span is one individual step within that trace (e.g., a retrieval step or one model call). A trace is composed of spans, giving step-level visibility rather than an all-or-nothing view — so when something fails you can identify which step caused it.

**3. (Practical) A user reports the app "got worse" this week, but you changed no code. How does observability help?**
It lets you check for drift: compare recent traces against older ones for the same kinds of prompts. Lower-quality outputs, changed latency, or different token counts on unchanged inputs point to the provider having updated the model behind the same name. This diagnosis is only possible because you recorded historical traces — the core reason to add observability.

**4. (Practical) Why record token counts per call, and what does it protect against?**
Because providers bill per token for both input and output, so token counts translate directly to cost. Recording them per call lets you spot a spike — for example a bug that stuffs an oversized document into a prompt — immediately, rather than discovering the inflated cost on the monthly bill. It's how you catch cost blowups before they accumulate.

**5. (Gotcha) You added tracing to a multi-step app but can't tell which step is failing. What did you likely do wrong?**
You probably instrumented only the outermost function, producing one opaque span for the whole request. The fix is to decorate each meaningful step (retrieval, each model call, tool use) so each becomes its own nested span under the request's trace, giving per-step visibility. Also ensure you're capturing intermediate inputs/outputs, since the cause of a bad answer is usually an upstream step.

---

## Hour 2 — Eval Gates in CI

### The problem it solves

You can now *observe* your app (previous hour). But observing tells you about problems *after* they happen. You also want to *prevent* bad changes from ever reaching users. The danger is specific to AI: because output quality is fuzzy and the model is non-deterministic, you can make a change — tweak a prompt, swap a model — that quietly makes answers *worse* without breaking any code. Ordinary tests won't catch it, because the code still runs. This hour is about automatically checking *quality* before a change ships.

### Evals, explained from zero

An **evaluation** (or **eval**) is a way to score the quality of an AI output. An **evaluator** is the thing that produces the score. It can be:
- A **rule-based** check — a simple deterministic test ("does the answer contain the required word?", "is the output valid JSON?", "is it under N words?").
- An **LLM-as-judge** — using a second LLM to grade the first LLM's answer against criteria you write in plain language. (This is convenient but is itself a fallible model call — see the gotcha.)

To run evals you need a **dataset**: a fixed collection of test cases, each with an input and often an expected or reference output. It's the AI equivalent of a test suite. You run your app on every case in the dataset and score the results with your evaluators, producing a quality measurement you can compare across versions.

### CI and gates

**CI** stands for **Continuous Integration** — an automated system that runs checks on your code every time you propose a change (typically when you push code or open a change for review). Its job is to catch problems automatically before the change is merged and shipped. Ordinary CI runs code tests; here you add *eval* runs to it.

A **gate** is a pass/fail barrier in that automated pipeline: if the checks don't meet a defined threshold, the change is blocked from proceeding. An **eval gate**, therefore, is a rule in CI that runs your evals on the dataset and **blocks the change if quality falls below a threshold** you set. This is how you stop a quality regression from reaching users automatically, without a human having to remember to check.

The pattern: *change proposed → CI runs the app over the eval dataset → evaluators score the outputs → if the score is below the threshold, the gate fails and the change is blocked.*

> **Gotcha — non-determinism makes naive eval gates flaky.** Because the model can give different outputs each run, an eval might pass one time and fail the next on the *same* code — a **flaky** test (one that passes/fails inconsistently). If your gate demands a perfect score, normal variability will randomly block good changes. Design gates around *thresholds and aggregates* (e.g., "at least 90% of cases pass," or scores averaged over the set) rather than demanding every single case pass every single time, and consider running multiple times where it matters.

> **Gotcha — LLM-as-judge is fallible and costs money.** Each judged case is another paid model call, so a large dataset judged by an LLM adds cost and time to every CI run. And the judge is itself an LLM that can be wrong or biased. Use rule-based evaluators where a deterministic check suffices (they're free, fast, and reliable), and reserve LLM-as-judge for genuinely subjective quality that rules can't capture — and treat its scores as a strong signal, not absolute truth.

> **Gotcha — a gate is only as good as its dataset.** If your eval dataset doesn't include the cases that matter (especially past real failures), the gate will happily pass changes that break those cases. Grow the dataset over time: whenever a real bad output slips through, add that exact case to the dataset so it's checked forever after. A stale, thin dataset gives false confidence.

### Hands-on exercise (Hour 2)

1. Build a small **eval dataset** for your app: 8–15 input cases covering typical uses and a couple of known tricky ones, with expected outputs or clear pass criteria.
2. Write at least one **rule-based evaluator** (e.g., "the answer is valid JSON," or "the answer mentions the required fact") and, if your task is subjective, one **LLM-as-judge** evaluator with written criteria.
3. Run the evals locally over the dataset and record the overall score. Note any **flaky** cases that vary between runs.
4. Add the eval run to your **CI** so it runs automatically on a proposed change, and define an **eval gate**: a threshold (e.g., "≥90% of cases pass") that blocks the change if not met.
5. **Prove it works both ways:** make a change you know is fine and confirm the gate passes; then deliberately worsen a prompt so quality drops and confirm the gate *blocks* it.

**Success looks like:** an eval dataset, at least one working evaluator, evals running automatically in CI with a threshold-based gate, and a demonstration that the gate passes a good change and blocks a quality-lowering one.

### Interview questions (Hour 2)

**1. (Conceptual) What is an eval, and what's the difference between a rule-based evaluator and LLM-as-judge?**
An eval is a way to score the quality of an AI output; an evaluator produces the score. A rule-based evaluator is a deterministic check (valid JSON, contains a required fact, under a length) — free, fast, and reliable. LLM-as-judge uses a second LLM to grade the output against written criteria — flexible for subjective quality but itself fallible and costing a model call per case. Use rules where they suffice; reserve LLM-as-judge for genuinely subjective quality.

**2. (Conceptual) What is an eval gate in CI and what problem does it solve?**
CI (Continuous Integration) automatically runs checks on every proposed change. An eval gate is a pass/fail barrier in that pipeline that runs your evals over a dataset and blocks the change if quality falls below a set threshold. It solves the AI-specific danger that a change (a prompt tweak, a model swap) can silently worsen output quality without breaking code — the gate catches quality regressions automatically before they reach users.

**3. (Practical) Why can't you just require every eval case to pass perfectly on every CI run?**
Because LLMs are non-deterministic — the same code can produce different outputs run to run, so a demand for a perfect score turns normal variability into flaky failures that randomly block good changes. Instead, design gates around thresholds and aggregates (e.g., ≥90% pass, or averaged scores) and run multiple times where it matters, so the gate tolerates expected variability while still catching real regressions.

**4. (Practical) When would you choose a rule-based evaluator over LLM-as-judge?**
Whenever a deterministic check can capture what "correct" means — valid format, presence of a required fact, length limits, exact-match fields. Rule-based checks are free, fast, and reliable, adding no cost or fallibility to CI. Reserve LLM-as-judge for subjective qualities rules can't express (tone, helpfulness, coherence), accepting its added cost and treating its scores as a strong signal rather than ground truth.

**5. (Gotcha) Your eval gate passes a change that then causes a real user-facing failure. What went wrong and how do you improve?**
The eval dataset didn't include a case representing that failure, so the gate had nothing to catch it — a gate is only as good as its dataset. Improve by adding that exact failing case to the dataset so it's checked on every future change, and more generally grow the dataset over time from real production failures, so coverage expands as you learn where the app actually breaks.

---

## Hour 3 — Deploy the Backend

### The problem it solves

Your **backend** — the server-side part of the app that holds the logic and calls the model — runs on your laptop. Nobody else can reach it. **Deployment** is putting your code somewhere it runs reliably and is reachable over the internet; the machine it runs on is a **server**. This hour deploys the backend so the outside world (including your frontend, deployed next hour) can call it.

### The core concepts you need

**Where AI backends run.** AI backends have a wrinkle: some need a **GPU** (Graphics Processing Unit — a specialized chip good at the parallel math models require) if they run a model *themselves*, while backends that merely *call an external model provider* just need an ordinary server. Know which yours is: if you're calling a hosted model over its API, you likely need only a normal app host; if you run a model locally, you need GPU-capable infrastructure. This choice determines which kind of platform fits.

**Platforms.** Rather than configuring a bare server yourself, you use a platform that runs your app for you. The common shapes:
- **Serverless function platforms** run your code on demand and bill only for the time it runs — good for bursty workloads and available with GPUs for model-running.
- **App platforms** run a continuous backend as a service with minimal configuration — good for a standard always-available API backend.

For an MVP calling an external model, a straightforward app platform is usually the simplest choice.

**Containers.** Most platforms deploy your app as a **container** — a self-contained bundle that packages your app together with everything it needs to run, so it behaves identically on any machine. This solves "works on my laptop, breaks on the server" by making the environment reproducible. You often describe the container once, and the platform builds and runs it.

### The steps that trip beginners

**Environment variables in production.** Recall your secrets — the model-provider **API key**, database passwords, the observability key — live in **environment variables** (config kept outside code). The ones on your laptop do **not** automatically exist on the platform. You must set each one in the platform's configuration at deploy time.

> **Gotcha — "works locally, breaks in production" is almost always missing environment variables.** The number-one first-deploy failure is the deployed app having no API key (or a wrong one) because you forgot to set it on the platform. Before debugging anything exotic, verify every secret is present in the production environment.

**Regions and latency.** A **region** is the geographic location of the data center your app runs in. **Latency** is the travel-time delay between machines. For an AI backend whose main job is calling a model provider, the dominant delay is often the model call plus the distance from your server to the *provider* — so placing your backend near the provider can matter more than placing it near the user. Don't optimize the wrong hop.

> **Gotcha — the AI endpoint is exposed and costs money per call.** Once your backend is public, its model-calling route can be hit by anyone, and each call costs tokens. Ensure it requires **authentication** (verifying who the user is) and consider a **rate limit** (a cap on how often each user can call it) *before* it's publicly reachable, or a single bad actor can run up a large bill.

> **Gotcha — don't expose secrets in logs or error messages.** A deployed backend often logs errors. If an error message or log line includes a secret or full user data, you've leaked it into your logging system. Make sure production error output doesn't dump keys or sensitive input.

### Hands-on exercise (Hour 3)

1. Determine whether your backend needs a **GPU** (runs a model itself) or just an ordinary host (calls an external provider), and pick a fitting platform.
2. Prepare the app for deployment (often as a **container**); get it building on the platform.
3. Set **every** secret from your local `.env` as an **environment variable** in the platform's configuration — the model key, the observability key, any database credentials.
4. Deploy, then call your live backend route over the internet (with a tool like `curl`) and confirm it returns a real result — proving the model key and everything else are wired in production.
5. Confirm your AI route **requires authentication** when called directly against the live URL (an unauthenticated call should be rejected), so the paid endpoint isn't open to the world.

**Success looks like:** a backend live at a public URL, returning real results because all production environment variables are set, with the model-calling route protected by authentication.

### Interview questions (Hour 3)

**1. (Conceptual) What is deployment, and what determines whether an AI backend needs a GPU?**
Deployment is putting code somewhere it runs reliably and is reachable over the internet, on a machine called a server. Whether it needs a GPU (a chip good at the parallel math models require) depends on where the model runs: a backend that runs a model *itself* needs GPU-capable infrastructure, while one that merely *calls an external model provider* over its API needs only an ordinary app host. That choice determines which platform fits.

**2. (Conceptual) What is a container and what problem does deploying with one solve?**
A container is a self-contained bundle packaging your app with everything it needs to run, so it behaves identically on any machine. Deploying with one solves the "works on my laptop, breaks on the server" problem by making the runtime environment reproducible — the platform builds and runs the same bundle in production that you defined, eliminating differences in installed libraries or system setup.

**3. (Practical) Your app works locally but the model calls fail immediately after deploying. What's the first thing to check?**
Whether every secret — especially the model-provider API key — is set as an environment variable in the production platform's configuration. Local `.env` values don't transfer to the platform automatically, so the most common first-deploy failure is a deployed app with no key or a wrong one. Verify all production environment variables are present before investigating anything more exotic.

**4. (Practical) How should you think about which region to deploy an AI backend to?**
Consider where the latency actually lives. For a backend whose main job is calling an external model provider, the dominant delay is often the model call plus the distance from your server to the provider, not from the user to your server. So co-locating the backend near the provider can reduce total latency more than placing it near users — measure where time is spent rather than optimizing the user-to-server hop by default.

**5. (Gotcha) What must you ensure about the model-calling route before it's publicly reachable, and why?**
It must require authentication (verifying who the user is), and ideally a per-user rate limit. Once public, the route can be called by anyone, and each call costs tokens (money). Without authentication and limits, a single bad actor — or a bot — can hammer the endpoint and run up a large bill. Protecting the paid AI route before exposure is essential cost and abuse protection.

---

## Hour 4 — Deploy the Frontend

### The problem it solves

Your backend is live (previous hour). Now the **frontend** — the part users see and interact with in their browser — needs to be deployed and connected to that live backend, so real users get a working app at a real address. This hour deploys the frontend and handles the connection details that commonly break.

### The concepts

**Frontend hosting platforms.** Frontends (especially those built with modern web frameworks — a **framework** is a toolkit that structures how you build apps) are typically deployed on platforms purpose-built for them, often with a "connect your code repository, push to deploy" workflow: you link your code, and the platform builds and serves it globally with little configuration.

**The edge.** Many frontend platforms serve from **the edge** — servers distributed in many locations worldwide, close to users — so the app loads quickly wherever the user is, rather than from one distant data center.

**Environment variables, again — with a critical twist.** The frontend also needs configuration, most importantly *the address of your deployed backend* so it knows where to send requests. But there's a crucial distinction:

> **Gotcha — frontend environment variables can be PUBLIC. Never put secrets in them.** Configuration exposed to browser-side code is visible to anyone who inspects the page. Frameworks usually mark browser-exposed variables specially (e.g., a required prefix). Your model-provider API key must **never** be a frontend variable — it belongs only on the backend. The frontend should only ever hold non-secret config like the backend's public URL. Putting a secret in a frontend variable exposes it to the world instantly.

### Connecting to the live backend

The frontend was talking to your *local* backend during development. Now point it at the *deployed* backend's URL (via a frontend environment variable). Then test the full path against the live URL.

> **Gotcha — CORS between deployed frontend and backend.** When a browser frontend calls a backend on a different **origin** (a different domain), the browser enforces **CORS** (Cross-Origin Resource Sharing) — a security rule that blocks the call unless the backend explicitly permits that origin. Your deployed frontend has a *different* origin than your deployed backend, so even if everything worked locally, the browser may block the calls. Configure the backend to allow your deployed frontend's origin specifically.

> **Gotcha — the backend URL changed; update it, don't hard-code it.** Beginners often hard-code `localhost` (the local address) somewhere and it ships to production, where it points at nothing. The backend address should come from an environment variable so local and production each use the right URL. Search for any hard-coded local addresses before deploying.

**Domains and environment config.** Platforms give you a default URL and let you attach a custom **domain** (your own web address, like `myapp.com`). You configure this in the platform's dashboard, along with all the frontend environment variables. Do a final check that production uses production values everywhere (production backend URL, production keys on the backend side), not leftover development ones.

> **Gotcha — mixing development and production configuration.** A classic bug is the deployed frontend pointing at a local backend, or the backend still using a development database. Keep a clear separation, and verify at deploy time that every environment value is the production one.

### Hands-on exercise (Hour 4)

1. Deploy your frontend to a frontend hosting platform (connect the repository or use its command-line tool) and confirm the site loads at its public URL.
2. Set the **backend URL** as a frontend **environment variable**, and confirm no secret (especially the model key) is present in any frontend variable.
3. Point the frontend at your **deployed backend** and attempt the core interaction against the live URLs.
4. **If browser calls fail,** check for **CORS**: confirm the deployed backend route works when called directly, then configure the backend to allow your deployed frontend's origin.
5. Walk the full flow on the live site — including a forced error — to confirm real end-to-end behavior; then (optionally) attach a custom **domain**.

**Success looks like:** a live frontend at a public address, connected to the live backend (CORS resolved), completing the core interaction with real results, with no secrets in frontend configuration and production values used throughout.

### Interview questions (Hour 4)

**1. (Conceptual) What is "the edge" and why do frontend platforms serve from it?**
The edge is a network of servers distributed in many locations worldwide, close to users, rather than one central data center. Frontend platforms serve from the edge so the app loads quickly for users wherever they are, minimizing the travel-time latency between the user and the server delivering the site. It's about fast global delivery of the user-facing experience.

**2. (Conceptual) Why can frontend environment variables be public, and what must never go in them?**
Because browser-exposed configuration is visible to anyone inspecting the page, frameworks treat certain frontend variables as public (often marked with a required prefix). Non-secret config like the backend's public URL is fine there. Secrets — above all the model-provider API key — must never be frontend variables, because that would expose them to the world instantly; secrets belong only on the backend.

**3. (Practical) Everything worked locally, but after deploying, the frontend's calls to the backend are blocked by the browser. What's the likely cause and fix?**
Likely CORS (Cross-Origin Resource Sharing): the deployed frontend and backend are on different origins, and the browser blocks cross-origin calls unless the backend explicitly permits that origin. Even though local development may have shared an origin or been permitted, production differs. The fix is to configure the deployed backend to allow the deployed frontend's specific origin, so the browser permits the requests.

**4. (Practical) How do you make sure the frontend talks to the right backend in both local and production environments?**
Store the backend URL in an environment variable rather than hard-coding it, and set the appropriate value per environment — the local backend URL locally, the deployed backend URL in production. This avoids the classic bug of a hard-coded `localhost` shipping to production (where it points at nothing). Verify at deploy time that production uses the production backend URL, not a leftover development value.

**5. (Gotcha) A deployed app behaves strangely — sometimes hitting a local backend or an old database. What category of mistake is this?**
Mixing development and production configuration. It happens when environment values aren't cleanly separated per environment — e.g., a hard-coded local address ships to production, or the backend still uses a development database. The fix is strict separation of dev and prod config through environment variables and a deploy-time check that every value in production is the intended production one.

---

## Hour 5 — Demo and Content

### The problem it solves

Your product is live and working (previous hours). But a working product that nobody understands or notices might as well not exist. This hour is about *communicating* the product: creating the materials — a demo video, screenshots, and written **marketing copy** (the persuasive text that explains and sells the product) — that let others quickly grasp what it does and why they'd want it. Building is only half of shipping; the other half is making the value legible to people who weren't in your head while you built it.

### The demo video

A **demo video** is a short screen recording showing the product in use. Its job is to let a viewer understand the product's value in under a minute, by *seeing* it work rather than reading about it. A **screen recording** captures what's on your screen (and optionally your narration) as a video file.

The durable principle: **show the value fast.** Open on the core benefit, not on setup or sign-up. A viewer decides within seconds whether to keep watching, so lead with the product doing the useful thing, not with menus and preamble.

A simple, effective structure:
1. **The hook (first few seconds):** the problem or the payoff, immediately. "Ever spent an hour doing X? Watch this."
2. **The core demo:** the product performing its one core action, start to visible result. This is most of the video.
3. **The close:** what it is and how to get it (name, one-line description, where to find it).

> **Gotcha — don't demo the boring parts.** Sign-up flows, loading screens, and configuration are not the value; they bury it. Cut straight to the useful outcome. If a step is slow, edit it out or speed it up — the viewer doesn't need to watch a model think for eight seconds.

> **Gotcha — show a real, relatable example.** A demo with a generic "test 123" input teaches the viewer nothing about the product's value. Use a concrete, realistic example that mirrors what a real user actually wants — the specific person and pain the product was built for. Relatable beats impressive-but-abstract.

> **Gotcha — keep it short and rehearse the path.** Long demos lose viewers; a tight under-a-minute (or a couple of minutes at most) clip that never fumbles beats a rambling one. Do a dry run so the on-screen actions are smooth and you don't hit an error live.

### Screenshots and marketing copy

**Screenshots** are still images of the product, used where a video won't play or a quick glance is needed (a listing, a post, a landing page). Capture the product in its most compelling, populated state — showing real (or realistic) content, not an empty screen.

**Marketing copy** is the written explanation. The core discipline (the same one good interfaces follow): describe the product from the *user's* side — what problem it solves and what they can do — in plain, specific language, not internal jargon or vague hype. A useful skeleton: a one-line description (what it is, for whom), a short "the problem" statement, and a short "what it does" statement, each concrete.

> **Gotcha — describe the benefit, not the mechanism.** Beginners write copy about *how* it works ("uses retrieval-augmented generation with a vector database") when users care about *what they get* ("get instant, accurate answers from your own documents"). Lead with the benefit in the user's terms; the mechanism is at most a footnote.

> **Gotcha — be specific, not clever.** Vague, punny, or buzzword-laden copy ("Revolutionize your synergy with AI!") communicates nothing. Specific, plain claims about the real benefit are more persuasive and more credible than clever abstractions.

### Hands-on exercise (Hour 5)

1. Write your **one-line description** first: what the product is, for whom, and the benefit — in the user's plain terms, no mechanism.
2. Plan a **demo** using the hook → core demo → close structure, choosing a *real, relatable example* (the actual person and pain from your product's purpose). Write the few sentences you'll say or show.
3. **Record** a short screen recording of the core action producing a real result. Edit out sign-up, loading, and any slow or fumbled parts; keep it tight.
4. Capture **2–3 screenshots** of the product in a populated, compelling state.
5. Draft short **marketing copy**: the one-liner, a "the problem" sentence, and a "what it does" sentence — each concrete and benefit-led. Read it back and cut any jargon or hype.

**Success looks like:** a short, tight demo video leading with real value, a few compelling screenshots, and plain benefit-focused copy — a package that lets a stranger understand your product in under a minute.

### Interview questions (Hour 5)

**1. (Conceptual) What is the job of a demo video, and what's the single most important principle in making one?**
Its job is to let a viewer understand the product's value in under a minute by *seeing* it work rather than reading about it. The most important principle is to show the value fast: open on the core benefit or problem, not on setup or sign-up, because viewers decide within seconds whether to keep watching. Lead with the product doing the useful thing.

**2. (Conceptual) Why is communicating the product considered part of shipping, not an optional extra?**
Because a working product nobody understands or notices delivers no value — building is only half of shipping. The materials that make the value legible to people who weren't in your head while building (a demo, screenshots, plain copy) are what actually connect the product to users. Without them, even a genuinely useful product effectively doesn't exist to its potential audience.

**3. (Practical) You're recording a demo but the model takes eight seconds to respond. What do you do?**
Don't make the viewer watch it think — edit that pause out or speed it up. Demoing slow, boring parts (loading, sign-up, configuration) buries the value; the viewer doesn't need real-time waiting. Cut straight to the useful outcome so the video stays tight and value-focused, keeping the whole clip short and smooth by rehearsing the path beforehand.

**4. (Practical) How should you choose the example you show in a demo?**
Pick a real, relatable example that mirrors what an actual user wants — ideally the specific person and pain the product was built for. A generic "test 123" input teaches the viewer nothing about the value, while a concrete, realistic scenario lets them immediately see how the product would help them. Relatable and specific beats abstract or impressive-but-meaningless.

**5. (Gotcha) A beginner's marketing copy reads: "Leverages RAG and a vector DB to revolutionize productivity." What's wrong and how would you rewrite it?**
Two problems: it describes the *mechanism* (RAG, vector DB) instead of the *benefit* users care about, and it's vague hype ("revolutionize productivity") rather than specific. Rewrite in the user's plain terms, leading with the concrete benefit — e.g., "Ask questions about your own documents and get instant, accurate answers." Specific benefit-led copy is more persuasive and credible than clever, jargon-laden abstraction.

---

## Hour 6 — Publish and Launch

### The problem it solves

You have a live product and the materials to explain it (previous hours). The final step is **launching** — deliberately putting it in front of people so they actually try it. A launch is not "hope someone finds it"; it's actively sharing the product where your potential users already spend time. This hour is about doing that intentionally.

### Meet your audience where they are

The guiding principle: **publish where your audience actually is.** Different products have different natural homes, and posting in the wrong place reaches no one who cares. Common channels, each with a different character:

- **Social platforms** (short-form posts): quick, wide reach; good for the hook and the demo video. You share the one-liner and the demo, and interested people click through.
- **Professional networks**: reach a work-oriented audience; good when your product is for professionals or businesses.
- **Community sites and forums** (like tech-focused link-sharing communities): reach people specifically interested in new products/technology; can drive a burst of engaged, critical early users. These communities value substance and candor and tend to punish marketing fluff.
- **A blog post**: your own long-form space to tell the fuller story — the problem, how you built it, what you learned. It's durable (findable later) and links everything together.

You don't need all of them. Choose the ones where the people who have the problem your product solves actually gather.

> **Gotcha — tailor the message to each channel; don't paste the same thing everywhere.** Each channel has its own norms and audience. A short punchy post fits a social platform; a candid "here's what I built and why" fits a technical community; a detailed narrative fits a blog. Copy-pasting identical text everywhere reads as spam and underperforms on every channel.

> **Gotcha — technical communities reward honesty and punish hype.** On product-focused and developer communities, over-polished marketing language and inflated claims tend to backfire — the audience is skeptical and vocal. Be direct about what the product does and honestly about its current limitations. Candor earns credibility there; hype invites a pile-on.

### Prepare for the launch actually working

A launch can succeed, and success brings problems you should pre-empt:

> **Gotcha — a spike of real users can break things and run up costs.** If your launch works, many people hit your app at once. This can overwhelm the backend and — critically for AI — cause a surge of paid model calls. Before launching, make sure your paid AI endpoint has **authentication** and ideally a **rate limit** (a cap on calls per user), and be aware of your cost exposure. A viral launch with no cost controls can produce a shocking bill.

> **Gotcha — your observability is now essential, not optional.** The observability you added earlier is exactly what you'll rely on during a launch to see errors, latency, and cost in real time as strangers use the app in ways you didn't anticipate. Have the dashboard open. This is the moment it earns its keep.

> **Gotcha — be ready to respond.** Launches generate immediate feedback, questions, and bug reports. Being present to respond quickly — fixing an obvious bug, answering questions, thanking early users — substantially affects how the launch goes. A launch is an active event you attend, not a fire-and-forget post.

### After the launch

A launch is a beginning, not an ending. The feedback and the observed real-world behavior feed directly back into the earlier stages: real failures become new **eval** cases (so they're caught forever after), observed problems guide the next changes, and deferred "nice-to-have" features can now be prioritized by *what real users actually asked for* rather than what you guessed. Shipping is a loop, not a finish line.

> **Gotcha — don't measure launch success only by vanity numbers.** A spike of views or clicks feels good but can be hollow. What matters is whether people actually got value — completed the core action, came back, gave useful feedback. Watch the meaningful signals (real usage of the core feature) over the flattering-but-shallow ones.

### Hands-on exercise (Hour 6)

1. **Identify your channels:** name the one or two places your actual potential users gather, and why each fits your product. Skip channels where your audience isn't.
2. **Write a tailored message for each chosen channel** — a short punchy version for a social platform, a candid substance-first version for a technical community, and/or a fuller narrative for a blog post. Do not reuse identical text.
3. **Pre-launch safety check:** confirm your paid AI endpoint requires authentication and (ideally) has a rate limit, and confirm you know your cost exposure. Open your observability dashboard.
4. **Publish** to your chosen channels, leading with the demo/one-liner from the previous hour.
5. **Be present:** for the launch window, watch your observability dashboard, respond to feedback and questions, and note every real failure or request — then write down which ones become new eval cases or next-iteration features.

**Success looks like:** the product published where its real audience is, with channel-tailored messaging, launched safely (protected paid endpoint, cost awareness, observability watched), and with real feedback captured to feed the next iteration — completing the ship-and-improve loop.

### Interview questions (Hour 6)

**1. (Conceptual) What does it mean to "launch" a product, and what's the guiding principle for where to do it?**
Launching means deliberately putting the product in front of people so they actually try it — actively sharing it, not hoping someone stumbles on it. The guiding principle is to publish where your audience actually is: the specific channels where people who have the problem your product solves already gather. Posting in the wrong place reaches no one who cares, however good the product or message.

**2. (Conceptual) Why is a launch described as a beginning rather than an ending?**
Because the feedback and observed real-world behavior feed back into the earlier stages: real failures become new eval cases caught forever after, observed problems guide the next changes, and deferred features get prioritized by what real users actually asked for rather than guesses. Shipping is a loop of ship-and-improve, and the launch generates the real-world signal that drives the next iteration.

**3. (Practical) How should you adapt your message across different launch channels?**
Tailor it to each channel's norms and audience: a short, punchy post for a social platform; a candid, substance-first, honest-about-limitations post for a technical/developer community; a fuller narrative (problem, build story, lessons) for a blog. Don't paste identical text everywhere — that reads as spam and underperforms. Matching tone and depth to the channel and its audience is what makes each land.

**4. (Practical) What should you check and have ready before publishing, given the launch might succeed?**
That your paid AI endpoint requires authentication and ideally a per-user rate limit, and that you know your cost exposure — because a spike of real users means a surge of paid model calls that can overwhelm the backend and produce a large bill. Also have your observability dashboard open to watch errors, latency, and cost in real time, and be present to respond quickly to feedback and bugs.

**5. (Gotcha) You launch on a technical community with polished marketing language and get a hostile response. What did you misjudge?**
That technical and product-focused communities reward honesty and punish hype. Over-polished marketing language and inflated claims read as fluff to a skeptical, vocal audience and invite a pile-on. The better approach there is directness: plainly state what the product does and be honest about its current limitations. Candor earns credibility in those communities, whereas the marketing register that works elsewhere backfires.

---

## Gotchas summary table

| # | Gotcha | Why it bites | What to do |
|---|--------|--------------|------------|
| 1 | Logging only the final answer | The cause of a bad answer is usually an upstream step | Record intermediate spans, not just the output |
| 2 | Sensitive data captured in traces | Debugging tool becomes a copy of personal/secret data | Decide what to record; use masking/redaction |
| 3 | Instrumenting only the outer function | One opaque span; can't tell which step failed | Decorate each step as a nested span |
| 4 | Demanding perfect eval scores | Non-determinism makes gates flaky, blocking good changes | Use thresholds/aggregates, not per-case perfection |
| 5 | Over-using LLM-as-judge | Costs a model call per case; itself fallible | Prefer rule-based checks; reserve judge for subjective quality |
| 6 | Thin/stale eval dataset | Gate passes changes that break uncovered cases | Grow the dataset from real failures over time |
| 7 | Missing production environment variables | "Works locally, breaks in prod" — no key on the platform | Set every secret in the platform's config at deploy |
| 8 | Unprotected public AI endpoint | Anyone can call it; each call costs money | Require auth + rate limit before it's reachable |
| 9 | Secrets in frontend env vars / logs | Browser vars and logs are visible; keys leak | Keep secrets backend-only; scrub logs; frontend holds only public config |
| 10 | CORS between deployed frontend & backend | Different origins; browser blocks the calls | Allow the deployed frontend's origin on the backend |
| 11 | Hard-coded localhost / mixed dev-prod config | Deployed app points at nothing or the wrong service | Backend URL from an env var; verify prod values at deploy |
| 12 | Demoing the boring parts / abstract examples | Buries the value; teaches the viewer nothing | Show value fast with a real, relatable example; cut setup |
| 13 | Copy about mechanism / vague hype | Users care about benefit; buzzwords don't persuade | Lead with the concrete benefit in the user's plain terms |
| 14 | Same message pasted to every channel | Reads as spam; underperforms everywhere | Tailor message to each channel's norms and audience |
| 15 | Hype on honesty-valuing communities | Skeptical audiences punish inflated claims | Be direct and candid about what it does and its limits |
| 16 | No cost controls at a successful launch | A user spike surges paid model calls → big bill | Protect the endpoint, know cost exposure, watch observability |

## Quick reference card

**Phase 1 — Observability**
- **Observability** = recording inputs/outputs/steps/timings/cost to understand behavior afterward.
- **Trace** = the full record of one request; **span** = one step inside it. Record intermediate spans, not just the output.
- Instrument with a **decorator**; keys in **environment variables**; mask sensitive data before it's stored.

**Phase 2 — Eval gates in CI**
- **Eval** = scoring output quality; **evaluator** = rule-based (free, reliable) or **LLM-as-judge** (flexible, fallible, paid).
- **Dataset** = fixed test cases. **CI** = automated checks on every change. **Eval gate** = block a change if quality is below a threshold.
- Use **thresholds/aggregates** (not per-case perfection) to survive non-determinism; grow the dataset from real failures.

**Phase 3 — Deploy backend**
- **Deployment** = making code reachable on a **server**. GPU only if you run a model yourself; else an ordinary host.
- Deploy as a **container** (reproducible environment). **Set every secret as a production environment variable** (top first-deploy failure).
- Mind **regions/latency** (often co-locate with the provider); protect the paid AI route with **auth + rate limit**; don't leak secrets in logs.

**Phase 4 — Deploy frontend**
- Host on a frontend platform (connect-repo, push-to-deploy); often served from **the edge** for speed.
- Frontend env vars can be **public** → **never put secrets there** (model key stays backend-only); frontend holds only the backend's public URL.
- Fix **CORS** (allow the deployed frontend's origin on the backend); backend URL from an env var, not hard-coded; use production values throughout.

**Phase 5 — Demo & content**
- **Demo video:** hook → core demo → close; **show value fast**, real relatable example, cut boring parts, keep it short and rehearsed.
- **Screenshots** in a populated state; **marketing copy** leads with the **benefit** in plain user terms, specific not clever.

**Phase 6 — Publish & launch**
- **Publish where your audience is**; **tailor the message per channel**; technical communities reward **honesty**, punish hype.
- Pre-launch: protect the paid endpoint, know cost exposure, **watch observability**, be present to respond.
- A launch is a **loop, not a finish line**: real failures → new eval cases; real requests → next features. Measure real value, not vanity numbers.

**Golden rules**
1. Record intermediate steps; you can't debug what you didn't observe.
2. Gate quality in CI with thresholds, not perfection; grow the dataset from real failures.
3. Every secret must be set in the production environment — and never in the frontend or logs.
4. Resolve CORS and use production config; keep the paid AI endpoint authenticated and rate-limited.
5. Show value fast with a real example; write copy about the benefit, not the mechanism.
6. Launch where your audience is, tailor per channel, watch observability live, and feed feedback back into the loop.
