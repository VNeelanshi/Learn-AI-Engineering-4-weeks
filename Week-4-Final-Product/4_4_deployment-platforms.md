# Deploying AI Applications: Serverless GPUs, Model Hosting, App Platforms, and the Edge

A complete beginner's tutorial. No prior knowledge assumed. Every term is defined the first time it appears.

---

## Hour 1 — Modal

### The problem, from first principles

You've written some code that uses AI — maybe it runs a **large language model** (an **LLM**: a big AI system, like the one behind ChatGPT, that generates text) or processes images. It works on your laptop. Now you want it to run *somewhere other than your laptop* so that other people, or other programs, can use it. Putting code somewhere it can run reliably and be reached by others is called **deployment**, and the machine it runs on is a **server** (a computer whose job is to run software and respond to requests over the internet).

Two problems make AI deployment harder than deploying ordinary code:

**Problem 1 — GPUs.** A **GPU** (Graphics Processing Unit) is a specialized chip originally built for graphics that turns out to be excellent at the massively parallel math AI models need. Many AI tasks are far too slow on a normal **CPU** (Central Processing Unit — the general-purpose chip in every computer) and effectively require a GPU. GPUs are expensive and you usually don't own one powerful enough.

**Problem 2 — idle cost.** If you rent a GPU server and leave it running 24/7, you pay for every hour even when nobody is using your app. AI apps often have bursty, unpredictable traffic — busy for a minute, silent for an hour. Paying for a GPU to sit idle is wasteful.

### What "serverless" actually means

**Serverless** is a confusing name: there are still servers. What it means is that *you* don't manage them. You hand the platform your code, and it runs that code on demand — spinning up a machine when a request arrives and shutting it down when the work is done — and bills you only for the time your code actually ran. You never think about provisioning, patching, or scaling machines. The servers exist; they're just not your concern.

The key payoff for AI: **serverless GPU** means you get GPU power only for the seconds your function runs, and pay nothing while idle. This directly solves Problem 2.

**Modal** is a platform for running your Python code — including on GPUs — in a serverless way. You describe what you want (which GPU, what libraries), write ordinary Python functions, and Modal handles putting them on cloud machines and running them on demand.

### How Modal works: functions and images

The central idea in Modal is that you take a normal Python **function** (a named, reusable block of code) and mark it to run *in the cloud* instead of locally. You do this with a **decorator** — a marker placed directly above a function that changes how it behaves without rewriting its body.

```python
import modal

app = modal.App("my-first-app")          # a named container for your functions

# An "image" describes the environment your code runs in.
image = modal.Image.debian_slim().pip_install("torch")

@app.function(image=image, gpu="A10G")   # <-- run this in the cloud, on a GPU
def run_model(prompt: str) -> str:
    # heavy AI code here; it executes on a cloud GPU, not your laptop
    ...
```

Two terms in that snippet matter:

An **image** is a complete, self-contained description of the environment your code needs — the operating system, the installed libraries, everything — so it runs identically every time regardless of what's on your laptop. (Building a reproducible environment this way is a core deployment concept you'll meet again.) In Modal you build the image in Python: start from a base, then add the libraries you need (`pip_install(...)` installs Python packages).

The `gpu="A10G"` argument requests a specific type of GPU. You ask for the hardware declaratively — you state what you want and the platform provides it — rather than buying and configuring a machine.

### Deployment patterns you'll actually use

Modal supports a few common shapes, and knowing *which fits when* is the practical skill:

- **On-demand functions** — call a cloud function from your local code or another service; it runs and returns a result. Good for batch jobs and background processing.
- **Web endpoints** — expose a function as a URL so other programs (like your app's frontend) can call it over the internet. This is how you'd serve model predictions to a web app.
- **Scheduled functions** — run automatically on a timer (e.g., nightly). Good for recurring jobs.

> **Gotcha — cold starts.** A **cold start** is the delay when a serverless function runs for the first time (or after being idle), because the platform must spin up a fresh machine, load your image, and load your model into memory before it can respond. For a large AI model, loading weights (the model's learned numbers) into GPU memory can take many seconds. Serverless saves money on idle time but pays for it with latency on the first request. This is the central trade-off. Modal offers ways to keep some capacity warm (ready to respond instantly) at extra cost — you're literally trading money for lower latency.

> **Gotcha — statelessness.** Serverless functions are typically **stateless**: they don't remember anything between calls, and the machine may be thrown away after each run. Do not store data "in the function" expecting it to persist. Anything that must survive between calls goes in external storage (a database, a storage bucket, or a persistent volume the platform provides).

> **Gotcha — loading the model on every call.** A beginner mistake is loading the model *inside* the request function, so it reloads on every single call — brutally slow. The pattern is to load the model once when the container starts (Modal provides mechanisms for this, like class-based setup that runs once), then reuse it across many requests handled by that warm container.

### Hands-on exercise (Hour 1)

1. Install Modal (`pip install modal`) and authenticate following its setup (`modal setup`).
2. Write a Modal app with one `@app.function` that does something trivially cloud-worthy — start CPU-only to keep it simple: e.g., a function that takes a number and returns it squared, just to see remote execution work.
3. Run it with `modal run your_file.py` and confirm it executed *in the cloud* (the output/logs will indicate remote execution).
4. Now define a `modal.Image` that `pip_install`s one library, and use it in the function — proving you control the environment.
5. **Reflection (no GPU spend needed):** write two sentences on where a cold start would appear if this function loaded a multi-gigabyte model, and where you would put data that must persist between calls.

**Success looks like:** a function that ran on Modal's infrastructure rather than your machine, a custom image you defined in Python, and a written understanding of cold starts and statelessness.

### Interview questions (Hour 1)

**1. (Conceptual) What does "serverless" mean, and why is it especially attractive for AI workloads?**
Serverless means you don't manage the servers — you hand the platform your code, it runs on demand (spinning machines up per request and down when idle), and bills only for actual run time. It's attractive for AI because GPUs are expensive and AI traffic is often bursty; serverless GPU gives you GPU power only for the seconds your code runs and charges nothing while idle, avoiding paying for an idle GPU 24/7.

**2. (Conceptual) What is a Modal "image" and what problem does it solve?**
An image is a complete, self-contained description of the environment the code runs in — OS, libraries, everything — defined in Python. It solves reproducibility: the code runs identically every time in the cloud regardless of what's installed on your laptop, eliminating "works on my machine" failures.

**3. (Practical) You have a model-inference function and want your web app's frontend to call it. Which Modal pattern do you use?**
A web endpoint — exposing the function as a URL so other programs can call it over the internet. On-demand functions suit batch/background work and scheduled functions suit timed recurring jobs, but serving predictions to a frontend needs a reachable HTTP endpoint.

**4. (Practical) When is the money-for-warmth trade-off worth paying on a serverless GPU platform?**
When cold-start latency would hurt the user experience — e.g., an interactive app where the first request after idle must respond fast. Keeping capacity warm costs money even when idle, so it's worth it for latency-sensitive interactive workloads and not worth it for infrequent batch jobs where a few seconds of startup delay is acceptable.

**5. (Gotcha) A developer's serverless model function is slow on every single request, not just the first. What's the likely mistake?**
They're probably loading the model inside the request function, so the multi-gigabyte weights reload on every call. The fix is to load the model once at container startup (e.g., Modal's class-based one-time setup) and reuse it across requests handled by that warm container, so only genuine cold starts pay the load cost — not every request.

---

## Hour 2 — Replicate

### The problem it solves

Sometimes you don't want to write and manage the serving code at all — you just want to *run a model* and get results, or *publish a model* so others (or your own app) can run it via a simple call. **Replicate** is a platform focused on running machine-learning models as a hosted service: you can run thousands of existing community models with a simple API call, and you can package and publish your own model so it becomes callable the same way.

An **API** (Application Programming Interface) is a defined way for one program to talk to another over the internet — you send a request in an agreed format and get a structured response. Replicate turns "run this model" into a plain API call, so your app doesn't need a GPU or any ML setup of its own.

### The core idea: Cog

The piece that makes Replicate work is **Cog**. Cog is an open-source tool (open-source = the code is public and free to use) for packaging a machine-learning model into a **container** — a self-contained bundle that includes the model, its code, and everything it needs to run, so it behaves identically anywhere. (This is the same reproducible-environment idea as Modal's "image," just a different tool.)

Cog's job is to hide the annoying parts of ML deployment: it sets up the GPU environment, the model server, and a standard prediction API for you, based on a small configuration file where you declare the model's inputs and outputs. You define, in effect, "this model takes a text prompt and a number, and returns an image," and Cog produces a runnable, callable package from that.

The mental model: **Cog packages a model → Replicate hosts and runs that package → your app calls it via API.**

### Running an existing model

The most common first use is running a model someone else already published. You call Replicate's API with the model's identifier and your inputs, and get back the result. Because it's just an API call, your app can be tiny — no GPU, no model files, no ML libraries locally.

```python
import replicate

output = replicate.run(
    "some-user/some-model:version-id",
    input={"prompt": "a watercolor fox"}
)
# `output` is the model's result (e.g., an image URL)
```

> **Gotcha — asynchronous predictions.** Many models take seconds to minutes to run (image generation, large LLMs). A **synchronous** call waits for the whole thing to finish before returning; if it's slow, your request may **time out** (be cut off for taking too long). The robust pattern is **asynchronous**: you start a prediction, immediately get an ID back, and then either poll (ask "done yet?" periodically) or use a **webhook** — a URL Replicate calls when the result is ready. Design for async for anything slow, or you'll hit timeouts.

> **Gotcha — cold starts here too.** If a model hasn't been run recently, the first request must load it onto a GPU, adding startup delay — the same cold-start trade-off as any on-demand GPU platform. Popular/warm models respond faster; a rarely-used one may lag on the first call.

### When Replicate fits — and when it doesn't

Being honest about fit is the practical lesson.

**Replicate fits well when:** you want to run existing community models quickly; you want to publish a model for others to call without building serving infrastructure; you value a simple, uniform API over fine-grained control; your traffic is moderate and you're happy paying per-use.

**Replicate fits poorly when:** you need very low, predictable latency at high volume (per-use hosted models can be pricier and less controllable at scale than running your own dedicated infrastructure); you need deep custom control over the serving stack; or your workload is so constant that dedicated always-on hardware would be cheaper than per-second billing.

> **Gotcha — per-use cost math.** Per-second/per-run pricing is wonderful at low volume and can become *expensive* at high, steady volume. Do the arithmetic: at some traffic level, a dedicated machine (or a serverless-function platform) may cost far less. "Convenient" and "cheapest at scale" are not the same thing.

### Hands-on exercise (Hour 2)

1. Create a Replicate account and get an API token (a secret key that authenticates your requests — keep it in an environment variable, never in code).
2. Using the Python client (`pip install replicate`), run one existing public model with a simple input and print the result.
3. Convert the call to the **asynchronous** style: start the prediction, get its ID, and poll for completion in a loop until it's done. Notice the difference from the blocking call.
4. Read Cog's docs and identify the small configuration file where a model's inputs/outputs and environment are declared — you don't need to build one, just locate and understand its role.
5. **Reflection:** write two sentences estimating at roughly what usage level you'd reconsider per-use hosting in favor of dedicated infrastructure, and why.

**Success looks like:** one successful synchronous run, one asynchronous run using polling, an understanding of Cog's packaging role, and a written sense of the cost trade-off.

### Interview questions (Hour 2)

**1. (Conceptual) What is Cog and how does it relate to Replicate?**
Cog is an open-source tool that packages a machine-learning model into a container — bundling the model, code, and environment so it runs identically anywhere — and auto-generates a standard prediction API and GPU setup from a small config declaring inputs/outputs. Replicate hosts and runs Cog-packaged models so your app can invoke them via a simple API call. Cog packages; Replicate hosts and serves.

**2. (Conceptual) What is an API, and why does calling a model via API let your app stay simple?**
An API is a defined way for programs to communicate over the internet — a structured request in, a structured response out. Calling a model via API means the heavy work (GPU, model files, ML libraries, serving) lives on the provider's side, so your app just sends inputs and receives outputs, needing no GPU or ML setup of its own.

**3. (Practical) When does Replicate fit a project well, and when does it fit poorly?**
Well: quickly running existing community models, publishing your own model without building infrastructure, valuing a simple uniform API, and moderate per-use traffic. Poorly: needing very low predictable latency at high volume, needing deep control of the serving stack, or having constant heavy traffic where dedicated always-on hardware would be cheaper than per-use billing.

**4. (Practical) A model takes 40 seconds to run. How should you call it and why?**
Asynchronously: start the prediction, get an ID immediately, then poll for completion or register a webhook that Replicate calls when the result is ready. A synchronous call that waits 40 seconds risks timing out (being cut off for taking too long) and ties up your request; async avoids timeouts and frees your app to do other work.

**5. (Gotcha) Your Replicate bill grows alarmingly as traffic scales. What's happening and what would you evaluate?**
Per-use (per-second/per-run) pricing is cheap at low volume but can become expensive at high, steady volume. You'd do the cost arithmetic comparing per-use hosting against dedicated always-on hardware or a serverless-function platform; beyond some traffic threshold, dedicated infrastructure often costs far less. Convenience and lowest-cost-at-scale are different goals.

---

## Hour 3 — fly.io and Railway (App Platforms)

### The problem they solve

The previous hours were about running *models* and *functions*. But a real product usually has a whole **backend** — the server-side part of an application that holds the logic, talks to a database, and exposes an API for the frontend to call. (The **frontend** is the part users see and interact with, usually in a browser.) You need somewhere to run that backend continuously, reachable on the internet.

You *could* rent a bare cloud server and configure everything yourself — the operating system, networking, security, restarts — but that's a lot of undifferentiated work. An **application platform** (or **app platform**) sits above raw servers and handles that plumbing for you: you give it your app (usually as a container), and it runs, exposes, and keeps it alive with minimal configuration. **fly.io** and **Railway** are two such platforms, both popular for hosting AI backends.

### How they work: containers and a bit of config

Both platforms center on **containers** (the self-contained app-plus-environment bundles introduced earlier — the industry-standard way to package a deployable app). You typically point the platform at your code or a container definition, set a few options, and it builds and runs it. Railway leans toward "connect your repository, we'll figure out how to build and run it" simplicity; fly.io gives you more explicit control via a small configuration file. Both spare you from managing the underlying machine.

### Regions: why *where* your server runs matters

A **region** is the geographic location of the data center your app runs in (e.g., a facility in Virginia vs. one in Frankfurt). This matters because of **latency** — the time it takes for data to travel between the user and your server. Physics sets a floor: a user in Europe talking to a server in the US pays a round-trip delay no software can remove. Both platforms let you choose regions (and fly.io in particular emphasizes running your app in *multiple* regions close to users). For a snappy experience, put your backend near the people using it.

> **Gotcha — the AI-call latency reality.** Here's a nuance specific to AI backends: if your backend's main job is to call an external LLM provider, the dominant delay is usually the *model call itself*, plus the distance from your server to the *provider*, not from the user to your server. Placing your backend in the same region as your model provider can matter more than placing it near the user. Measure where the time actually goes before optimizing region for the wrong hop.

### Scaling: handling more traffic

**Scaling** means adjusting capacity to match demand. Two kinds:
- **Vertical scaling** — give one machine more power (more CPU/RAM). Simple, but has a ceiling.
- **Horizontal scaling** — run *more copies* of your app and spread requests across them. This is how you handle large traffic. Each copy is an **instance**.

Both platforms support running multiple instances and adjusting their size. Some setups can **autoscale** — automatically add or remove instances as traffic rises and falls. **Scale-to-zero** is a related feature where the app shuts down entirely when idle (saving money) and starts back up on the next request — which reintroduces a **cold start** (startup delay), the same trade-off seen throughout this tutorial.

> **Gotcha — state and horizontal scaling.** The moment you run more than one instance, you can no longer store important data *inside* an instance's memory, because different requests hit different instances and each has its own memory. Shared **state** (data that must be consistent across requests) must live in an external, shared place: a managed database or a shared cache. Storing a user's session in one instance's memory breaks the instant a second instance exists.

> **Gotcha — GPU availability.** These app platforms are excellent for ordinary backends but are not primarily GPU-serving platforms. If your backend needs to run a heavy model *itself* on a GPU, you may be better calling out to a GPU platform (like the serverless-GPU or model-hosting options from earlier hours) rather than expecting rich GPU support here. Check current GPU offerings before assuming.

> **Gotcha — secrets and environment variables.** Your backend needs API keys and database passwords. Never bake these into your code or container image. Both platforms provide a way to set **environment variables / secrets** — configuration values stored securely by the platform and injected into your app at runtime — so secrets stay out of your source code.

### Hands-on exercise (Hour 3)

1. Pick **one** of the two platforms and create an account plus install its command-line tool (the program you run in a terminal to deploy).
2. Take a minimal backend — a tiny web server that returns "hello" on one route is plenty — and deploy it. Confirm you can reach its public URL from a browser.
3. Set one **secret / environment variable** through the platform (e.g., a fake `API_KEY`) and have your app read it at runtime, proving secrets live outside your code.
4. Choose a **region** close to you (or, thinking about the gotcha, near where a model provider would be) and note how region selection is exposed.
5. **Reflection:** write two sentences on what would break if you scaled this app to three instances while storing a counter in memory, and where that counter should live instead.

**Success looks like:** a live backend at a public URL, a secret injected via the platform rather than hard-coded, awareness of region selection, and a written understanding of why in-memory state breaks under horizontal scaling.

### Interview questions (Hour 3)

**1. (Conceptual) What is an application platform and what does it save you from doing?**
An app platform sits above raw cloud servers and runs your application (usually as a container) with minimal configuration, handling the plumbing — provisioning, networking, exposing a public URL, restarts, keeping it alive. It saves you from renting and manually configuring a bare server (OS, networking, security, process management), letting you focus on your app rather than infrastructure.

**2. (Conceptual) Explain horizontal vs. vertical scaling.**
Vertical scaling gives a single machine more power (CPU/RAM) — simple but capped by the biggest available machine. Horizontal scaling runs more copies (instances) of the app and distributes requests across them, which is how you handle large traffic. Horizontal scaling is more elastic but requires shared state to live outside any single instance.

**3. (Practical) Your AI backend mainly forwards requests to an external LLM provider. How should you think about region choice?**
Recognize that the dominant latency is usually the model call plus the distance from your server to the provider, not from the user to your server. So placing your backend in the same region as the model provider may reduce total latency more than placing it near the user. Measure where time is actually spent before choosing a region to optimize the right hop.

**4. (Practical) When would you enable scale-to-zero, and what's the cost of doing so?**
Enable it for apps with intermittent traffic where saving money during idle periods matters more than instant response — e.g., internal tools or low-traffic services. The cost is a cold start: when the app has scaled to zero, the next request must wait for it to start back up, adding latency to that first request after idle.

**5. (Gotcha) After scaling to multiple instances, users report being randomly logged out or seeing inconsistent data. What's the cause and fix?**
State (sessions, counters, cached data) is being stored in a single instance's memory, but requests now land on different instances, each with its own memory, so the data isn't shared. The fix is to move shared state into an external, shared store — a managed database or shared cache — so every instance reads and writes the same consistent data.

---

## Hour 4 — Vercel for Next.js

### The problem it solves

The earlier hours covered backends and models. This hour covers deploying the **frontend** — the part users actually see and click — with a focus on modern AI chat interfaces that stream responses. First, some grounding terms.

A **web framework** is a toolkit that structures how you build web applications. **Next.js** is a popular web framework built on **React** (a widely used JavaScript library for building user interfaces out of reusable components). Next.js is notable because it can run code *both* in the browser and on a server, blending frontend and backend in one project — which is convenient for AI apps that need a UI and some server-side logic to call model providers.

**Vercel** is the company that makes Next.js, and its platform is purpose-built to deploy Next.js apps with essentially no configuration: connect your code repository, and it builds, hosts, and serves your app on a global network. Deployment becomes "push your code, it's live."

### The edge, and edge functions

To understand Vercel's appeal for AI you need one concept: **the edge**. The **edge** refers to servers distributed in many locations around the world, close to users, rather than in one central data center. Content or code served "from the edge" reaches nearby users with low **latency** (travel-time delay) because it doesn't have to cross the globe.

An **edge function** is a small piece of your code that runs on those globally distributed edge servers, close to whoever is calling it, rather than in one region. For an AI chat app, running the request-handling at the edge means the connection between the user and your code is fast, wherever they are.

> **Gotcha — edge runtime limits.** Edge functions run in a stripped-down, lightweight environment to stay fast and lightweight, and that environment does *not* support everything a normal server does — some libraries and system features aren't available, and there are limits on execution time and memory. Heavy or long-running work (or code needing full server capabilities) may not run at the edge and belongs in a regular server function instead. Don't assume all your backend code will run at the edge.

### The Vercel AI SDK

Building an AI chat UI by hand involves fiddly plumbing: calling the model, receiving its output piece by piece, updating the screen as text arrives, managing the conversation history. The **Vercel AI SDK** is a toolkit (an **SDK** — Software Development Kit — is a bundle of tools and code that makes building for a platform easier) that handles this plumbing. It provides ready-made pieces for both the server side (calling model providers in a uniform way) and the browser side (managing chat state and updating the UI as responses arrive). We'll go deeper on its UI pieces in the streaming-focused material; here the point is that it exists to remove the repetitive glue code between a model and a web UI.

### Streaming, explained

**Streaming** is sending a response incrementally, piece by piece, as it's produced, instead of waiting for the whole thing and sending it at once. This matters enormously for LLMs because a model generates text one token at a time (a **token** is a chunk of text, roughly ¾ of a word), and a full answer can take many seconds. Without streaming, the user stares at a blank screen until the entire answer is ready. With streaming, words appear as they're generated — the familiar "typing" effect — which feels dramatically faster even though the total time is the same. The AI SDK plus Vercel's infrastructure makes streaming responses straightforward.

> **Gotcha — function timeouts vs. long generations.** Serverless/edge functions have a maximum execution time. A long LLM generation could exceed a short timeout and get cut off mid-answer. Streaming helps (data flows continuously, and the connection stays active), but you still must ensure your function's configured timeout comfortably exceeds your longest expected generation, or long answers will be truncated.

> **Gotcha — secrets belong on the server, never in the browser.** Your model-provider API key must live in server-side code / environment variables, never in browser-side code. Anything sent to the browser is fully visible to the user — a key placed there is instantly exposed and can be stolen and abused. The AI SDK's server-side pieces exist partly so the key stays on the server while the browser only talks to *your* server.

> **Gotcha — cost is user-controllable if you're careless.** Because each message costs tokens and users can send many, an unprotected public AI endpoint can be driven to run up large bills (intentionally or not). Add limits — rate limiting (capping how often a user can call), authentication, and maximum token caps — before exposing a model endpoint to the open internet.

### Hands-on exercise (Hour 4)

1. Create a minimal Next.js app (its docs provide a one-command starter) and get it running locally.
2. Create a free Vercel account, connect the project (via its Git repository or the Vercel CLI), and deploy it. Confirm the live public URL works.
3. Set your model-provider API key as an **environment variable in Vercel's dashboard** — proving the secret lives server-side and is never in browser code.
4. Add a single server route using the Vercel AI SDK that calls a model and **streams** the response; observe text arriving incrementally rather than all at once.
5. **Reflection:** write two sentences identifying (a) one piece of code that must stay server-side and why, and (b) what you'd add before making this endpoint public to protect against runaway cost.

**Success looks like:** a deployed Next.js app on Vercel with a working streaming model response, the API key stored as a server-side environment variable, and a written understanding of the secret-placement and cost-protection gotchas.

### Interview questions (Hour 4)

**1. (Conceptual) What is "the edge," and why does running code there help an AI chat app?**
The edge is a network of servers distributed in many locations worldwide, close to users, rather than one central data center. Running request-handling code at the edge (an edge function) puts it physically near each user, minimizing the travel-time latency of the connection between the user and your code — making the app feel responsive globally.

**2. (Conceptual) What is streaming and why does it matter so much for LLM responses?**
Streaming sends a response incrementally, piece by piece, as it's produced, rather than all at once at the end. It matters for LLMs because they generate text token by token and a full answer can take many seconds; streaming shows words as they appear (the "typing" effect), which feels far faster and avoids leaving the user staring at a blank screen, even though total generation time is unchanged.

**3. (Practical) Why must your model-provider API key never be placed in browser-side code, and how does the AI SDK help?**
Anything sent to the browser is fully visible to the user, so a key placed there is immediately exposed and can be stolen and abused (running up your bill or misusing your account). The AI SDK provides server-side pieces that call the provider from your server, so the key stays server-side and the browser only ever talks to your own server, never directly to the provider with your key.

**4. (Practical) When would code need to run in a regular server function rather than an edge function?**
When it needs capabilities the lightweight edge environment doesn't support — certain libraries, full system features — or when it's heavy or long-running and would exceed edge limits on execution time or memory. The edge is for fast, lightweight request handling; heavier or fuller-capability work belongs in a standard server function.

**5. (Gotcha) A long answer from your deployed chatbot keeps getting cut off partway through. What are the likely causes and fixes?**
The serverless/edge function's maximum execution time is probably shorter than the generation takes, truncating long answers. Fixes: use streaming so data flows continuously and the connection stays active, and configure the function's timeout to comfortably exceed your longest expected generation. Also confirm you're not hitting an edge-runtime limit that a regular server function would avoid.

---

## Gotchas summary table

| # | Gotcha | Why it bites | What to do |
|---|--------|--------------|------------|
| 1 | Cold starts on serverless GPU | First request must spin a machine + load model weights → slow | Keep capacity warm (costs money) for latency-sensitive apps |
| 2 | Expecting serverless functions to remember state | They're stateless; the machine may be discarded after each call | Put persistent data in external storage (DB, bucket, volume) |
| 3 | Loading the model inside the request function | Model reloads every call → every request is slow | Load once at container startup; reuse across requests |
| 4 | Synchronous calls to slow models | Long runs time out and tie up the request | Use async: start prediction, poll or use a webhook |
| 5 | Per-use pricing at high steady volume | Convenient but can get expensive at scale | Do the cost math; compare against dedicated/always-on infra |
| 6 | Optimizing region for the wrong hop | For AI backends the model call/provider distance often dominates | Measure where time goes; consider co-locating with the provider |
| 7 | In-memory state under horizontal scaling | Requests hit different instances with separate memory | Move shared state to an external database/cache |
| 8 | Assuming app platforms serve GPUs richly | They're built for ordinary backends, not heavy GPU serving | Call out to a GPU platform for heavy model inference |
| 9 | Hard-coding secrets in code/images | Secrets get exposed and abused | Use platform environment variables / secrets |
| 10 | Assuming all code runs at the edge | Edge runtime is limited (libraries, time, memory) | Put heavy/long/full-capability work in regular server functions |
| 11 | API keys in browser-side code | Anything in the browser is visible to the user | Keep keys server-side; browser talks only to your server |
| 12 | Unprotected public AI endpoint | Users can drive up token cost intentionally or not | Add auth, rate limiting, and max-token caps before going public |
| 13 | Function timeout shorter than generation | Long answers get truncated mid-response | Stream, and set timeout above your longest expected generation |

## Quick reference card

**Universal concepts**
- **Deployment** — putting code where it runs reliably and is reachable by others; runs on a **server**.
- **CPU vs GPU** — general-purpose chip vs. specialized chip for the parallel math AI needs.
- **Container / image** — a self-contained bundle of app + environment that runs identically anywhere.
- **Cold start** — startup delay when a machine/model must be spun up and loaded before responding.
- **Latency** — travel-time delay between user and server. **Scaling** — vertical (bigger machine) vs. horizontal (more instances).
- **Environment variables / secrets** — config (API keys, passwords) stored outside code, injected at runtime.

**Modal — serverless functions (incl. GPU)**
- Mark Python functions with `@app.function` to run in the cloud on demand; pay only for run time.
- Define the environment as a Python-built **image**; request hardware declaratively (`gpu=...`).
- Patterns: on-demand functions · web endpoints (URL) · scheduled functions.
- Watch: cold starts, statelessness, load-model-once (not per request).

**Replicate — hosted model running/publishing**
- Run existing models or publish your own; invoke via a simple **API** call — no local GPU needed.
- **Cog** packages a model into a container with an auto-generated prediction API; Replicate hosts it.
- Use **async** (poll or webhook) for slow models. Watch per-use cost at high volume.

**fly.io / Railway — app platforms for backends**
- Run a continuous **backend** (as a container) with minimal config; public URL, restarts handled.
- Railway = connect-repo simplicity; fly.io = more explicit control + multi-region emphasis.
- Choose **regions** by where latency actually lives (often near the model provider for AI backends).
- Horizontal scaling needs **shared external state**. Not primarily GPU-serving platforms.

**Vercel — Next.js frontend + edge**
- **Next.js** = React-based framework running code in browser and server; **Vercel** deploys it with ~zero config.
- **Edge functions** run globally close to users (fast) but in a limited runtime.
- **Vercel AI SDK** removes the model↔UI glue; enables **streaming** (token-by-token "typing").
- Keep keys server-side; mind function timeouts vs. long generations; protect public endpoints from runaway cost.

**Golden rules**
1. Match the tool to the job: serverless functions (Modal), hosted models (Replicate), continuous backends (fly.io/Railway), frontends + edge (Vercel).
2. Every on-demand GPU choice trades idle savings against cold-start latency — decide which you're optimizing.
3. Stateless/scaled systems keep shared data in external storage, never in instance memory.
4. Secrets live in server-side environment variables — never in code, images, or the browser.
5. Design slow work as asynchronous and streaming; size timeouts above your longest generation.
6. Do the cost arithmetic — convenient is not the same as cheapest at scale — and protect public endpoints.
