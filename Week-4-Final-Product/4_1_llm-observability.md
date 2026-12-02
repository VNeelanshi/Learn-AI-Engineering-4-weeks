# LLM Observability: Tracing, Evaluation, and Debugging Your AI Applications

## Hour 1 — Why Observability?

### The problem, before any tools

Imagine you build a small program that sends a question to a large language model (an **LLM** — a big AI system, like the one behind ChatGPT, that generates text one word at a time) and shows the answer to a user. It works when you test it. You ship it. Two weeks later a user complains the answers have gotten weird. You have no idea why, because all you ever saw was the final text on the screen. You never recorded *what you sent*, *what came back*, *how long it took*, or *how much it cost*. You are debugging blind.

**Observability** is the practice of recording enough information about what your system did internally so that you can later understand and explain its behavior. The word comes from control engineering: a system is "observable" if you can figure out its internal state just by looking at its outputs. For software, it means you deliberately emit records (logs, timing data, inputs, outputs) so nothing important is invisible.

Regular web applications have had observability tools for decades. LLM applications need their own flavor because they behave differently from normal code in three specific ways.

### Why LLMs need special observability

**1. They are non-deterministic.** "Deterministic" means the same input always gives the same output — like a calculator. LLMs are the opposite: send the exact same prompt (a **prompt** is the text instruction you give the model) twice and you can get two different answers. This happens because the model picks each next word using a controlled amount of randomness. A consequence: a bug might appear only 1 time in 20. If you don't record every run, you'll never catch it, because you can't reliably reproduce it on demand.

**2. They drift and regress silently.** **Drift** is when a system's behavior slowly changes over time even though you didn't change your code. This is very real with LLMs: the provider (the company hosting the model, like OpenAI or Anthropic) updates the model behind the same name, and your carefully tuned prompts start behaving differently. A **regression** is when something that used to work correctly now works worse. In normal code, a regression usually throws an error you can see. With LLMs, the code runs fine and returns text — it's just *worse* text. Nothing crashes, so nothing alerts you. Only recorded history reveals it.

**3. Failures are semantic, not mechanical.** A normal program fails by crashing or returning the wrong number. An LLM "fails" by being subtly wrong: it invents a fact (called a **hallucination** — a confident, fluent, but false statement), misreads the instruction, or answers a slightly different question. There's no exception, no stack trace. The only way to catch this is to look at the actual text and judge its quality.

### The vocabulary you'll see everywhere

Two words appear constantly in this field, so let's pin them down now.

A **trace** is the complete recorded story of one request through your system, from the user's input to the final output, including every step in between. If your app takes a question, searches a document, builds a prompt, calls the model, and returns an answer, the trace captures all of that as one connected record.

A **span** is one single step *inside* a trace. The document search is one span; the model call is another span. A trace is made of spans, the way a chapter is made of paragraphs. This matters because when something goes wrong, you want to know *which step* went wrong, not just that the whole thing was slow or wrong.

> **Gotcha:** Logging only the final answer is the most common beginner mistake. You must capture the *inputs and intermediate steps too*. When an answer is bad, 90% of the time the cause is upstream — a bad retrieved document or a malformed prompt — not the model itself. Without the intermediate spans, you'll waste hours blaming the wrong component.

### What you actually get from observability

Concretely, once you have tracing in place, you can answer questions you otherwise couldn't:

- *What exact prompt produced this bad answer?* (Debugging)
- *Are answers getting slower or more expensive this week than last?* (Drift and cost monitoring)
- *Did my prompt change last Tuesday make quality better or worse?* (Regression detection)
- *Which step in my pipeline is the bottleneck?* (Performance)

The tools in the rest of this tutorial exist to make capturing and reviewing this information easy.

> **Gotcha — cost and tokens.** LLM providers bill you per **token**. A token is a chunk of text, roughly ¾ of a word (so "observability" might be 4–5 tokens). You pay for both the tokens you send (input) and the tokens you get back (output). A single runaway prompt that accidentally includes a huge document can cost real money at scale. Recording token counts per call is not optional — it's how you catch cost blowups before the bill arrives.

### Hands-on exercise (Hour 1)

You don't need any special library for this exercise — the goal is to feel the problem before you're handed a solution.

1. Write (or open) any tiny script that calls an LLM once with a hard-coded question.
2. Add plain `print` statements (or write to a text file) that record, for that one call: a timestamp, the exact prompt string you sent, the exact response text you got back, and the number of seconds the call took (measure with your language's clock before and after).
3. Run it **five times** with the *same* prompt and save all five records.
4. Read your five records side by side. Note anything that differs between runs — wording, length, timing.

**What you should notice:** the responses are not identical even though the input was. That variability *is* the reason the rest of this tutorial exists. You've just built the crudest possible tracing by hand; the tools ahead automate exactly this and add structure.

### Interview questions (Hour 1)

**1. (Conceptual) What is observability, and why do LLM applications need it more than a typical CRUD web app?**
Observability is deliberately recording a system's inputs, outputs, and internal steps so you can understand its behavior after the fact. LLM apps need it acutely because they are non-deterministic (same input, different output), they drift and regress silently without crashing, and their failures are semantic (a plausible wrong answer) rather than mechanical (an exception). A normal app tells you when it breaks; an LLM app quietly gives worse answers, so you must record and inspect to notice.

**2. (Conceptual) Explain the difference between a trace and a span.**
A trace is the full record of a single request through the system from input to output. A span is one individual step within that trace (e.g., a retrieval step or one model call). A trace is composed of one or more spans, giving you step-level visibility instead of only an all-or-nothing view.

**3. (Practical) Your users report the assistant "got worse" this week but you changed no code. Where do you start?**
Start with drift: the model provider may have updated the model behind the same name. Compare recent traces against older ones — same prompts, different or lower-quality outputs, or changed latency/token counts point to drift. This is only possible if you have historical traces recorded, which is the whole argument for observability.

**4. (Practical) When would recording token counts per call save you real trouble?**
When diagnosing cost. Because you're billed per token for both input and output, a bug that stuffs an oversized document into a prompt can silently multiply cost. Per-call token records let you spot the spike immediately instead of discovering it on the monthly invoice.

**5. (Gotcha) A single answer is wrong. You logged only the final output. Why is that often not enough, and what should you have logged?**
The final output rarely reveals *why* it's wrong. The cause is usually upstream — a bad retrieved document, a malformed or truncated prompt, or wrong parameters. You should log the intermediate steps (spans): retrieved context, the fully assembled prompt, model parameters, and timing/token data, so you can locate the failing step instead of guessing.

---

## Hour 2 — LangSmith

### The problem it solves

In Hour 1 you traced a call by hand with `print` statements. That doesn't scale: you can't search thousands of print lines, you can't visualize a multi-step pipeline, and you can't measure quality over time. **LangSmith** is a hosted platform (you use it as an online service, run by a company called LangChain) built specifically to capture, store, view, and evaluate LLM traces. Think of it as the automated, searchable, visual version of what you did by hand.

You do **not** need to have used any particular framework to use LangSmith. It works with a plain script that calls an LLM directly.

### The four things LangSmith gives you

LangSmith organizes its features around four ideas: traces, datasets, evaluations, and the hub. We'll take them one at a time, always explaining the problem first.

#### 1. Traces

*Problem:* you need every request recorded automatically with its steps, timing, inputs, outputs, and cost — without writing logging code everywhere.

*Solution:* LangSmith captures **traces** (the full story of a request, as defined earlier) and **spans** (the individual steps within it) for you. In LangSmith, a captured run is stored in a **project** — just a named bucket that groups related traces, e.g. one project per app or per environment.

The simplest way to send data is a small decorator. A **decorator** is a marker you place directly above a function that adds behavior to it without you rewriting the function's body. In Python, LangSmith provides `@traceable`:

```python
from langsmith import traceable

@traceable
def answer_question(question: str) -> str:
    # your normal LLM-calling code goes here
    ...
```

With that one line above your function, every call is recorded as a trace and shipped to LangSmith. You configure *where* it goes with environment variables — settings you place outside your code, in your shell or a `.env` file:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="your-key-here"
export LANGSMITH_PROJECT="my-first-project"
```

An **API key** is a secret password-like string that proves your requests belong to your account. An **environment variable** keeps that secret out of your source code so you don't accidentally publish it.

> **Gotcha:** Never paste an API key directly into your code, and never commit it to version control (the system, like Git, that tracks your code history). Keys in public code get scraped and abused within minutes. Always load them from environment variables. Add your `.env` file to `.gitignore` so it's never uploaded.

> **Gotcha:** If you set `LANGSMITH_TRACING=true` but forget the API key, calls run normally but nothing appears in the dashboard — and there's often no loud error. If your traces aren't showing up, check the key first.

#### 2. Datasets

*Problem:* to know if a change helped, you need a fixed set of test cases to run against — not random one-offs.

*Solution:* a **dataset** in LangSmith is a saved collection of examples, where each example has an input and (optionally) an expected or reference output. It's the LLM equivalent of a test suite. You can build a dataset by hand, upload one, or — very conveniently — save interesting real traces from production straight into a dataset with a click. That last workflow is powerful: when a real user hits a bug, you capture that exact case as a permanent test so it can never silently break again.

#### 3. Online evals

First, definitions. An **evaluation** (or **eval**) is a way to score the quality of an output. An **evaluator** is the thing that produces the score — it can be a simple rule (e.g., "does the answer contain the required word?") or an **LLM-as-judge**, meaning you use a second LLM to grade the first LLM's answer against criteria you write in plain language.

- **Offline evals** run on a fixed dataset, usually before you ship a change, to compare versions.
- **Online evals** run automatically on *live production traffic* as real requests come in, scoring real answers continuously.

*Problem online evals solve:* offline testing can't catch everything, because real users do unexpected things. Online evals let you watch quality on live traffic and get alerted when it drops.

> **Gotcha:** LLM-as-judge is convenient but not free and not perfect. Each judgment is another paid model call, so scoring 100% of high-volume production traffic can get expensive — sample a percentage instead. And the judge is itself an LLM, so it can be wrong or biased; treat its scores as a strong signal, not absolute truth.

#### 4. The Hub (Prompt Hub)

*Problem:* prompts are the heart of your app, but if they live as strings scattered in code, you can't track versions, compare edits, or roll back a bad change.

*Solution:* the **Prompt Hub** is a place to store, version, and share prompts separately from your code. **Versioning** means every edit is saved as a numbered snapshot, so you can see history and revert. You can pull a specific prompt version into your app by name, which means you can improve a prompt without redeploying your whole application.

> **Gotcha:** Pulling a live prompt from the Hub at runtime means a prompt edit instantly affects production — great for iteration, dangerous if untested. Pin to a specific version number in production rather than always grabbing "latest," so a well-meaning edit can't unexpectedly change behavior for real users.

### Hands-on exercise (Hour 2)

1. Create a free LangSmith account and generate an API key from the settings page.
2. Set the three environment variables shown above (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`) in your shell or `.env` file.
3. Install the SDK (`pip install langsmith`), add `@traceable` above the function that calls your LLM, and run it three times with different questions.
4. Open the LangSmith web dashboard, find your project, and inspect one trace: read the input, the output, the latency, and the token/cost figures.
5. From that trace, save it as an example into a new dataset named `smoke-test`.

**Success looks like:** three traces visible in the dashboard and one example sitting in your `smoke-test` dataset. You've now replaced your hand-rolled `print` logging with a searchable, structured system.

### Interview questions (Hour 2)

**1. (Conceptual) What are the four core capabilities LangSmith provides, and what is each for?**
Traces (automatic recording of requests and their steps), datasets (saved collections of test examples with optional reference outputs), evals — offline and online — (scoring output quality, on fixed data or on live traffic), and the Prompt Hub (versioned storage of prompts separate from code). Together they cover recording, testing, quality monitoring, and prompt management.

**2. (Conceptual) What does the `@traceable` decorator do?**
It marks a function so that each call is automatically captured as a trace — inputs, outputs, timing, token/cost — and sent to LangSmith, without you writing logging code inside the function. A decorator adds behavior to a function without changing its body.

**3. (Practical) A real user hits an edge-case bug in production. How can LangSmith help you make sure it never silently recurs?**
Capture that exact production trace and save it as an example into a dataset. It becomes a permanent regression test: future changes can be run against that dataset (offline eval) so the specific failing case is checked every time before shipping.

**4. (Practical) When would you choose online evals over offline evals?**
Use online evals when you need to monitor quality on real, unpredictable production traffic continuously and get alerted to drops that fixed test sets wouldn't anticipate. Use offline evals when comparing versions against a controlled, fixed dataset before shipping. They complement each other.

**5. (Gotcha) You enabled tracing but nothing appears in the dashboard. What's the most likely cause, and what else commonly goes wrong with LLM-as-judge evals?**
Most likely the API key is missing or wrong, or the project name is misconfigured — tracing can be "on" while silently failing to authenticate. For LLM-as-judge: each score is a paid model call (so full-traffic scoring gets expensive — sample instead), and the judge is itself an LLM that can be wrong or biased, so treat scores as a signal, not ground truth.

---

## Hour 3 — Langfuse

### The problem it solves (and why a second option exists)

LangSmith is a hosted service you don't control: your trace data lives on someone else's servers, and you pay to use it. For some teams that's fine. For others it isn't — because of data privacy rules, cost at scale, or a preference to run their own infrastructure. **Langfuse** is an **open-source** observability platform for LLM apps that solves the same core problem (capturing, viewing, and scoring traces) while letting you run it yourself.

**Open-source** means the source code is published publicly and you're free to read it, modify it, and run your own copy. The practical upshot: with Langfuse you can **self-host** — run the software on your own servers so your trace data never leaves your control. (Langfuse also offers a hosted cloud version if you'd rather not run servers; you get to choose.)

> Why this matters for a beginner: the *concepts* — traces, spans, scores, datasets — are the same as in Hour 2. Observability is a category, not a single product. Learning a second tool mostly means learning that the ideas transfer and only the specifics differ.

### Self-hosting, explained plainly

**Self-hosting** means *you* run the application on infrastructure you control, instead of using a vendor's servers. The usual way to do this is with **containers**. A **container** is a self-contained package that bundles an application together with everything it needs to run, so it behaves the same on any machine. **Docker** is the most common tool for running containers, and **Docker Compose** is a companion tool that starts several containers together from one configuration file — useful here because Langfuse needs a few pieces running at once (the app itself plus a database to store traces).

In practice, self-hosting Langfuse for a first look is roughly:

```bash
# clone the project's code, then start it with Docker Compose
git clone https://github.com/langfuse/langfuse
cd langfuse
docker compose up
```

That brings up the Langfuse app and its database locally. You then open it in your browser, create a project, and get your keys.

> **Gotcha:** "Self-hosting" is not free even though the software is. *You* are now responsible for backups, upgrades, security patches, and uptime. For learning, running it locally is trivial; for real production self-hosting, budget for the operational work. Many teams start on the cloud version and self-host later only if a concrete need (like a compliance rule) forces it.

> **Gotcha:** The trace database will grow forever if you let it. High-traffic apps generate a lot of trace data. Plan for storage limits and a **retention policy** (a rule for how long you keep old data before deleting it) from the start, or you'll be surprised by disk usage.

### Sending data to Langfuse

Like LangSmith, Langfuse gives you an SDK and uses keys via environment variables. Langfuse uses a **public/secret key pair**: the public key identifies your project and the secret key authorizes writes. You point the SDK at your host (the cloud URL, or `http://localhost:3000` if self-hosted).

```bash
export LANGFUSE_PUBLIC_KEY="pk-..."
export LANGFUSE_SECRET_KEY="sk-..."
export LANGFUSE_HOST="http://localhost:3000"   # or the cloud URL
```

Instrumenting your code follows the same idea as before — a decorator that captures a function as a trace:

```python
from langfuse import observe

@observe()
def answer_question(question: str) -> str:
    ...
```

> **Gotcha:** The secret key (`sk-...`) is exactly that — secret. The public key is safer but still shouldn't be pasted into code. Same rule as always: environment variables, never committed to version control.

### Scoring

*Problem:* a trace tells you *what happened*, but not *whether it was any good*. You need to attach quality judgments to traces.

*Solution:* Langfuse uses **scores**. A **score** is a quality value attached to a trace or a step within it. Scores can come from several sources, and knowing the sources is the point:

- **Manual/human scores:** a person reviews a trace in the dashboard and rates it (e.g., thumbs up/down, or 1–5). This is the gold standard for correctness but doesn't scale.
- **Automated/programmatic scores:** your code computes a score with a rule (e.g., "output is valid JSON: yes/no") and sends it.
- **Model-based scores (LLM-as-judge):** a second LLM grades the output against written criteria. (**LLM-as-judge** = using one model to evaluate another's output.)
- **User feedback scores:** signals from real end users, like a thumbs-up button in your app, sent up as scores.

The power of scores is that they turn a pile of traces into measurable quality you can chart over time — so you can *see* a regression as a line going down.

> **Gotcha:** Don't conflate "a score exists" with "the answer is good." A high LLM-as-judge score just means another model approved it. Calibrate your automated scores against human review periodically — check that when a human says "bad," your automated score also says "bad." An uncalibrated judge gives you false confidence.

### Hands-on exercise (Hour 3)

1. Get Langfuse running: either start it locally with `docker compose up` from the cloned repo, or sign up for the cloud version — your choice.
2. Create a project and copy out the public key, secret key, and host URL into environment variables.
3. Install the SDK (`pip install langfuse`), add the `@observe()` decorator to your LLM-calling function, and run it a few times.
4. In the dashboard, open one trace and **manually score it**: give it a rating for whether the answer was actually good.
5. Add a simple programmatic score from code — for example, compute whether the output length is under some limit and send that as a score named `length_ok`.

**Success looks like:** traces visible in Langfuse with at least one human score and one programmatic score attached. You've now seen that the observability concepts from before transfer directly, and you've measured quality two different ways.

### Interview questions (Hour 3)

**1. (Conceptual) What does "open-source" and "self-hosting" mean, and why might a team want them for observability?**
Open-source means the code is public and freely modifiable and runnable. Self-hosting means running the software on infrastructure you control. Teams choose these to keep sensitive trace data on their own servers (privacy/compliance), to control cost at scale, or to customize behavior — rather than sending data to a vendor's cloud.

**2. (Conceptual) What is a "score" in this context, and what are the main sources a score can come from?**
A score is a quality value attached to a trace or step. Sources: human/manual review, automated/programmatic rules in code, model-based (LLM-as-judge), and end-user feedback (e.g., thumbs-up). Scores turn raw traces into measurable quality trends over time.

**3. (Practical) A compliance requirement says user data cannot leave your company's infrastructure. How does that influence your observability tool choice?**
It pushes you toward a self-hostable, open-source option so trace data stays on infrastructure you control, rather than a vendor-hosted-only service. You'd run it yourself (e.g., via containers/Docker Compose) and accept responsibility for its operation.

**4. (Practical) When is self-hosting the wrong choice, despite the software being free?**
When your team lacks the capacity to own backups, upgrades, security patches, and uptime, or when there's no concrete requirement forcing it. "Free software" still costs operational effort; for many teams a hosted/cloud version is cheaper overall until a real need (like a compliance rule) justifies self-hosting.

**5. (Gotcha) Your dashboard shows high automated scores but users still complain. What's wrong and how do you fix it?**
The automated scorer (likely LLM-as-judge or a shallow rule) is probably uncalibrated — a high score means "another model/rule approved it," not "users are satisfied." Fix it by periodically comparing automated scores against human review and real user-feedback scores, and adjusting the criteria until the automated signal actually tracks perceived quality.

---

## Hour 4 — Wire It Up

### The goal

The previous hours taught concepts and did isolated exercises. Now you connect real observability to an actual multi-step application you already have — an **agent**. For clarity: an **agent** is an LLM-powered program that does more than a single question-and-answer; it takes a goal, and in a loop it decides on steps, may call **tools** (external functions like a web search or a calculator that the model can invoke to get information or take action), reads the results, and repeats until it produces a final answer. The multi-step nature is exactly why observability matters here: there are many places to go wrong, and you want to see each one.

You'll pick **one** platform — the hosted service from Hour 2 or the open-source one from Hour 3. Either works; the goal is the same. Choose based on what you set up successfully in the earlier exercises.

### Why an agent needs tracing more than a single call

A one-shot Q&A has one place to fail. An agent has many: the initial planning step, each tool call, the interpretation of each tool's result, and the final synthesis. When an agent gives a bad answer, the useful question is *at which step did it go off the rails?* Only per-step spans answer that. This is the payoff of everything in this tutorial — turning an opaque loop into a readable sequence of steps.

### The core idea: nested spans mirror your agent's structure

You want your trace to *look like* your agent's actual shape: one overall trace for the whole request, with a child span for each meaningful step nested inside it. Both platforms support this with the same pattern — decorate the outer function, and decorate (or wrap) each inner step. Nesting a decorated function call inside another decorated function automatically creates a parent-child span relationship.

```python
# The pattern is identical in spirit on either platform;
# names differ (@traceable vs @observe()).

@traceable                      # outer: the whole agent run = one trace
def run_agent(goal: str) -> str:
    plan = make_plan(goal)      # each of these inner calls...
    result = call_tool(plan)    # ...becomes a nested span
    return synthesize(result)

@traceable                      # inner step -> child span
def call_tool(plan): ...
```

> **Gotcha:** If you only trace the top-level function, you get one big opaque span and lose the per-step visibility that's the entire point for an agent. Instrument the *inner* steps too — especially each tool call, since tools are where agents most often fail (a search returns nothing, an API errors, a result is misformatted).

> **Gotcha — sensitive data.** Traces capture inputs and outputs verbatim. If your agent handles personal or secret data, that data will land in your observability platform in plain view. Decide early what to record. Both platforms let you mask or redact fields; use it, or you may create a privacy problem while trying to debug.

### Add scoring so the trace is judged, not just recorded

Recording is half the job. Attach at least one automatic score to each agent run so quality is measurable, not just visible. Start simple: a rule-based score is enough (e.g., "did the agent produce a non-empty final answer within N steps?"). This gives you a number you can watch over time.

> **Gotcha — latency and cost of agents.** Because an agent makes *multiple* model calls per request, both its latency (total time) and its token cost are several times a single call's. Your trace will show this plainly — use it. A common discovery on first instrumenting an agent is that it's making far more calls (and costing far more) than expected, often due to an unnecessary loop.

### Hands-on exercise (Hour 4)

Using an existing multi-step agent of yours (or a minimal one you write for this: plan → call one tool → synthesize an answer):

1. Choose one platform and set its environment variables (as practiced in Hour 2 or Hour 3).
2. Decorate the **outer** agent function so the whole run is one trace.
3. Decorate **each inner step** — especially every tool call — so they appear as nested child spans.
4. Run the agent on two or three goals, then open one trace and confirm you can see the nested step structure, the timing per step, and the total token cost.
5. Attach one **programmatic score** to each run (e.g., `produced_answer: 1/0`, or `steps_used`), and confirm it appears on the trace.
6. Deliberately break one tool (make it return an error or empty result) and run again. Find, *from the trace alone*, which span failed.

**Success looks like:** a nested trace that mirrors your agent's steps, with per-step timing and cost, at least one score per run, and — critically — the ability to locate a deliberately introduced failure by reading the trace rather than by guessing. That final skill is the entire purpose of observability.

### Interview questions (Hour 4)

**1. (Conceptual) Why does an agent need tracing more urgently than a single question-answer call?**
An agent runs a multi-step loop — planning, one or more tool calls, interpreting results, synthesizing — so there are many independent places to fail, and failures are semantic (a plausible wrong answer) rather than a crash. Per-step spans let you identify *which* step went wrong; a single call has only one place to look, so the payoff of tracing is much larger for agents.

**2. (Conceptual) What is the relationship between a parent span and child spans, and how do you create it in practice?**
The parent span represents the overall operation (the whole agent run = the trace), and child spans represent the steps inside it, forming a tree that mirrors the agent's structure. In practice you create it by decorating/instrumenting both the outer function and each inner step; calling a decorated inner function within a decorated outer one automatically nests the child under the parent.

**3. (Practical) You instrumented only the top-level agent function. What did you lose, and what should you do?**
You lost per-step visibility — you now have one opaque span and can't tell which step failed or was slow. Instrument the inner steps as well, especially each tool call, since tools are the most common failure point (empty results, API errors, misformatted data).

**4. (Practical) On first tracing your agent, you notice it's far slower and more expensive than expected. What does the trace let you diagnose?**
The trace shows each model call as a span with its own timing and token count, so you can see how many calls the agent actually makes and where the time/cost goes. A frequent finding is an unnecessary loop or redundant tool calls inflating both latency and cost — visible immediately in the per-step breakdown.

**5. (Gotcha) Your agent processes users' personal data. What risk does adding tracing introduce, and how do you handle it?**
Tracing captures inputs and outputs verbatim, so personal or secret data will be copied into the observability platform in plain view — a potential privacy/compliance problem. Handle it by deciding upfront what to record and using the platform's masking/redaction features to strip or obscure sensitive fields before they're stored.

---

## Gotchas summary table

| # | Gotcha | Why it bites | What to do |
|---|--------|--------------|------------|
| 1 | Logging only the final output | The cause of a bad answer is usually an upstream step you didn't record | Capture inputs and all intermediate spans, not just the result |
| 2 | Ignoring token counts | Per-token billing means a runaway prompt silently multiplies cost | Record input/output tokens per call and watch for spikes |
| 3 | API keys pasted in code | Keys in code/version control get scraped and abused fast | Load all keys from environment variables; add `.env` to `.gitignore` |
| 4 | Tracing "on" but no key | Traces silently never arrive, often with no loud error | If nothing shows in the dashboard, check the key and project first |
| 5 | Scoring 100% of traffic with LLM-as-judge | Every judgment is a paid model call; costs balloon at scale | Sample a percentage of traffic instead of judging everything |
| 6 | Trusting LLM-as-judge as truth | The judge is itself a fallible LLM | Treat scores as a signal; calibrate against human review |
| 7 | Always pulling "latest" prompt in prod | An untested edit instantly changes production behavior | Pin production to a specific prompt version number |
| 8 | Assuming self-hosting is free | Software is free; ops (backups, patches, uptime) are not | Self-host only when a concrete need justifies the operational cost |
| 9 | Unbounded trace storage | Trace data grows forever on busy apps | Set a retention policy and storage limits from day one |
| 10 | Tracing only the outer agent function | You get one opaque span and lose per-step visibility | Instrument inner steps too, especially every tool call |
| 11 | Recording sensitive data verbatim | Personal/secret data lands in the platform in plain view | Decide what to record; use masking/redaction features |
| 12 | Confusing "score exists" with "answer good" | An automated approval isn't user satisfaction | Calibrate automated scores against human and real-user feedback |

## Quick reference card

**Core vocabulary**
- **Observability** — recording inputs, outputs, and internal steps so behavior can be understood after the fact.
- **Trace** — the full record of one request through the system, input to output.
- **Span** — one step inside a trace; traces are made of spans.
- **Token** — a chunk of text (~¾ word); you're billed per token, input and output.
- **Hallucination** — a confident but false model statement.
- **Drift** — behavior changing over time without a code change (often a provider model update).
- **Regression** — something that worked now working worse.

**Evaluation vocabulary**
- **Eval / evaluator** — scoring output quality / the thing that produces the score.
- **LLM-as-judge** — using a second LLM to grade the first's output.
- **Offline eval** — scoring against a fixed dataset (before shipping).
- **Online eval** — scoring live production traffic continuously.
- **Score** — a quality value attached to a trace; sources: human, programmatic, model-based, user feedback.
- **Dataset** — a saved collection of test examples (input + optional reference output).

**Platform A — hosted service (LangSmith)**
- Instrument with the `@traceable` decorator on a function.
- Env vars: `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`.
- Features: Traces · Datasets · Online/offline evals · Prompt Hub (versioned prompts).
- Data lives on the vendor's cloud.

**Platform B — open-source (Langfuse)**
- Instrument with the `@observe()` decorator on a function.
- Env vars: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`.
- Self-host with Docker Compose (`docker compose up`) or use its cloud version.
- Quality tracked via **scores** (human / programmatic / model-based / user feedback).

**Golden rules**
1. Trace the inner steps, not just the final output.
2. Keys in environment variables, never in code.
3. Make quality measurable: attach at least one score per run.
4. For agents, nest a span per step and inspect tool calls first when things break.
5. Watch latency and token cost — agents multiply both.
6. Mask sensitive data before it reaches the platform.
