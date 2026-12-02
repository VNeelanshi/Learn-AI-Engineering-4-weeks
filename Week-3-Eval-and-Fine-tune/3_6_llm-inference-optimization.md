# Optimizing LLM Inference: Caching, Routing, Batching, Streaming, and Speculative Decoding

A hands-on beginner's guide. No prior knowledge assumed. Every term is defined the first time it appears. Roughly 70% explanation, 30% practice — each section ends with an exercise, and every section closes with five interview questions and answers.

A few definitions to anchor us:

- **LLM (Large Language Model):** a program (like GPT or Claude) that takes text in and produces text out.
- **Token:** the small chunk of text (a word or word-piece) that a model reads and writes one at a time.
- **Inference:** the act of *using* a trained model to produce output (as opposed to training it).
- **API (Application Programming Interface):** the way your code sends a request to a model hosted by a provider and gets a response back.
- **Input tokens / output tokens:** you're billed separately for the tokens you send (input, i.e. the prompt) and the tokens the model generates (output). Optimizing inference is largely about reducing what you pay and how long users wait.

This guide is about making LLM applications cheaper and faster *without* changing what they do — five techniques, then a section on applying them.

---

## Section 1 — Prompt Caching

### The problem: you keep paying to re-read the same text

Most real LLM requests have a large *stable* part and a small *variable* part. A chatbot resends the same long system prompt (standing instructions) every turn; a document assistant resends the same 20-page document with each new question; an agent resends the same big catalog of tool definitions on every step. Every time, the provider re-processes all those identical tokens from scratch — and bills you for them at full price. That's wasted money and wasted time.

**Prompt caching** fixes this. When part of your prompt is identical to a recent request, the provider can reuse the computation it already did on that part, charging you far less for it and returning the first token faster. Importantly, what's cached is *not the response* — it's the internal work of processing the stable prefix. The model still generates a fresh answer every time.

> **Why the prefix, specifically?** Caches match from the *beginning* of the prompt forward (a **prefix match**). So the golden rule of caching is: **put stable content first, variable content last.** If your unique, per-request data (like the user's question) sits at the top, nothing after it can be cached.

### Two provider styles: automatic vs. explicit

There are two flavors, and the major providers differ:

**Automatic caching (e.g., OpenAI-style).** You do nothing. If your prompt is long enough (commonly a **1,024-token minimum**), the provider automatically checks whether it recently processed the same prefix, and if so, bills those matched input tokens at a discount (historically ~50%, and as low as ~10% of the normal input price on newer models). There's no separate charge for creating the cache — the first request just pays the normal rate, and later matching ones pay less. The upside is simplicity: no code changes, and no risk of paying a write premium for a cache that never gets hit. The trade-off is less control: the cache lifetime is opportunistic (roughly 5–10 minutes of inactivity), and you can't pin anything.

**Explicit caching (e.g., Anthropic-style).** You mark which part of the prompt to cache with a `cache_control` breakpoint. This gives you more control, at the cost of extra setup and a distinct pricing shape:

- **Cache write** (first time the content is cached): costs *more* than normal input — about **1.25× the base input price** for the default 5-minute lifetime, or **2× for a 1-hour lifetime**.
- **Cache read** (every later request that hits the cache): about **0.1× the base input price — a 90% discount.**

(A **TTL, Time To Live**, is how long the cache entry survives; the 5-minute timer refreshes each time the cache is used.) You can place up to four breakpoints, and caching references the prompt in the fixed order **tools, then system, then messages**, up to and including your breakpoint.

### The break-even math (why the write premium is fine)

Because an explicit cache *write* costs extra, caching only saves money if you get enough *reads*. The break-even is easy to hit:

- 5-minute TTL: you pay 1.25× once, then 0.1× on each hit. After the **first hit** you've already come out ahead.
- 1-hour TTL: you pay 2× once; you break even after about **two hits**.

So caching pays off for any workload that reuses a stable prefix more than once within the window. It does *not* help if your prefix changes every call, or if requests are spaced so far apart that the cache always expires between them.

> **Gotcha — don't put anything that changes inside the cached region.** A timestamp, a random ID, or the user's unique question placed *before* your cache breakpoint changes the prefix on every call, so you get a cache *miss* every time — and on explicit caching you pay the write premium repeatedly for nothing. Keep the cached region byte-for-byte stable.

> **Gotcha — don't cache the user's message.** With explicit caching, the cache key is everything up to the breakpoint. If you include the (always-different) user message in that region, it only ever hits on byte-identical messages, which is rare. Cache the system prompt / documents / tools; leave the user message outside.

> **Gotcha — short prompts don't cache at all.** Both styles have a minimum (commonly ~1,024 tokens). If your average request is small, caching won't fire — optimize elsewhere.

> **Gotcha — verify hits; don't assume.** Check the response's usage fields (e.g., `cached_tokens`, or `cache_read_input_tokens`/`cache_creation_input_tokens`) to confirm you're actually getting hits. A silently broken cache (from an unstable prefix) can cost you *more* than no cache, because of write premiums.

### Exercise 1 (hands-on)

1. Take any prompt you use that has a long stable part (a system prompt, a document, or a set of instructions) and a short variable part.
2. **Reorder it** so all stable content comes first and the variable content (the user's question) comes last. Confirm the stable part is over ~1,024 tokens.
3. If your provider uses explicit caching, add a `cache_control` breakpoint at the end of the stable region. If it's automatic, you're already set.
4. Send the same request **twice** and inspect the usage fields. Record the cached-token count on the second call — it should be non-zero.
5. Compute rough savings: if the stable part is N tokens and reads cost 0.1× (or 0.5×), how much cheaper is the second call's input than the first?

### Interview questions — Section 1

**Q1 (conceptual). What does prompt caching actually cache, and why does prompt *ordering* matter?**
It caches the provider's computation over a stable prompt prefix (not the response), so identical prefixes can be reused cheaply and faster. Ordering matters because caches match from the beginning of the prompt forward, so stable content must come first and variable content last — anything variable near the top prevents everything after it from being cached.

**Q2 (conceptual). Contrast automatic and explicit prompt caching.**
Automatic (OpenAI-style) requires no code, has no write premium, and caches any sufficiently long prefix opportunistically, but gives less control over what is cached and for how long (read discounts also vary by model, from ~50% historically to ~90% on some newer models). Explicit (Anthropic-style) requires marking a `cache_control` breakpoint and charges a write premium (1.25×/2×), in exchange for a ~0.1× read price, multiple breakpoints, and a choice of TTL.

**Q3 (practical). You have a 30k-token document reused across many questions in a session. How do you cache it, and when does it pay off?**
Place the document (and system prompt/tools) as a stable prefix with a cache breakpoint at its end, questions last. With explicit caching you pay ~1.25× once and ~0.1× per subsequent question; it pays off after the first cache hit, which any multi-question session easily reaches.

**Q4 (gotcha). A team added explicit caching but their bill went *up*. What likely happened?**
Their cached region probably wasn't stable — e.g., a timestamp, per-request ID, or the user's question sat inside it — so every call was a cache miss that still paid the write premium. Fix: make the cached prefix byte-identical across calls and keep variable content outside the breakpoint.

**Q5 (gotcha). Caching seems to do nothing for your app. Name two likely causes.**
(1) Prompts are under the ~1,024-token minimum, so caching never activates. (2) The stable content isn't actually first (variable data is near the top), so prefixes never match — or requests are spaced beyond the cache TTL so entries expire between calls. Verify via the usage cached-token fields.

---

## Section 2 — Model Routing

### The problem: you're using a sledgehammer for every nail

Providers offer a range of models: powerful, expensive ones and cheaper, weaker ones. If you send *every* request to your most expensive model, you overpay massively, because most requests are easy — a simple classification or a short factual reply doesn't need the flagship model. **Model routing** is the practice of dynamically choosing, per request, *which* model to use, so easy queries go to a cheap model and only hard ones go to the expensive one.

The typical setup is two models: a **strong** (expensive, high-quality) model and a **weak** (cheap, lower-quality) model. Research on this (notably the open-source **RouteLLM** framework) showed you can maintain roughly 95% of the strong model's quality while sending it only about a quarter of the queries — an ~85% cost cut on some benchmarks. The something the router learns — query difficulty — even transfers across different model pairs.

### Three routing strategies

**1. Rule-based routing.** Simple heuristics decide: keyword matches, prompt length, or which feature is calling. ("Code questions → strong model; FAQ lookups → weak model.") Cheapest to build, transparent, but brittle — it can't judge difficulty it wasn't told about.

**2. Classifier-based (predictive) routing.** A lightweight **classifier** — a small model that outputs a category or a difficulty score — looks at the query *before* you run any LLM and picks a model. (RouteLLM's BERT-based classifier runs in under ~10 milliseconds and needs no LLM call to decide.) It's fast (a single LLM call, no double work) and can be trained on your own labeled data, but it requires that labeled difficulty data up front and can be wrong about a query it misjudges.

**3. Cascade (fallback) routing.** Try the cheap model first; if its answer looks low-quality or the model signals low **confidence** (its own uncertainty), *escalate* to the expensive model. Its big advantage: you don't have to predict difficulty in advance — the cheap model's uncertainty drives the decision. Its cost: when it escalates, you pay for *two* calls and the user waits longer (double latency).

### Managed routers and proxies

You don't have to build this yourself. Products like **Martian**, and gateways like **OpenRouter** and **LiteLLM**, act as a **proxy** — a layer that sits between your app and the models. Your app sends every request to one endpoint; the proxy makes the routing decision, handles fallbacks, logs, and enforces budgets. The benefit is that routing policy can change without redeploying your app.

### The metrics that keep routing honest

Routing that isn't measured is guesswork. Track: the **routed traffic share** (what fraction went to each model), **cost per query**, **quality** (via an evaluation set or an LLM grading outputs), **latency**, and the **escalation rate** (for cascades, how often the cheap model failed and you re-ran on the expensive one).

> **Gotcha — a high escalation rate erases the savings.** If your cascade escalates more than ~30% of the time, either your cheap model is too weak for your traffic or your quality threshold is too strict. You're now paying for two calls on a third of requests — often worse than just using the strong model directly.

> **Gotcha — routing collapse.** Under a generous budget, naive routers tend to drift toward sending almost everything to the strongest model (because it's "safest"), quietly defeating the purpose. Monitor the traffic share; if the strong model's share keeps climbing toward 100%, your router has collapsed and needs retuning.

> **Gotcha — never route without a quality eval.** If you can't measure output quality, you can't tell whether routing is silently hurting users; the decisions become superstition. For premium products where a single bad answer risks losing a customer, the savings may not justify the risk — stick with the strong model until you have data showing a safe downgrade path.

### Exercise 2 (hands-on)

1. Pick a task with a clear mix of easy and hard inputs. Choose a strong model and a weak model.
2. Build the simplest **rule-based** router: e.g., route by input length or a keyword, sending obviously-easy inputs to the weak model.
3. Run 20 representative inputs through the router. Log which model each went to, plus a rough quality judgment and the cost.
4. Compute the routed traffic share and the estimated cost vs. sending all 20 to the strong model.
5. Sketch (in words) how you'd turn this into a **cascade**: what signal from the cheap model would trigger escalation, and what escalation rate would make you reconsider.

### Interview questions — Section 2

**Q1 (conceptual). What is model routing and what's the core assumption that makes it save money?**
Model routing dynamically selects which model handles each request, sending easy queries to a cheap model and hard ones to an expensive model. The core assumption is that most queries don't need the flagship model, so reserving it for the minority of hard cases cuts cost while preserving most of the quality.

**Q2 (conceptual). Compare classifier-based and cascade routing.**
Classifier routing predicts difficulty *before* running any model and picks one (one call, fast, but needs labeled training data and can misjudge). Cascade runs the cheap model first and escalates to the expensive one only if quality/confidence is low (no upfront difficulty prediction, but escalations cost a second call and add latency).

**Q3 (practical). Your cascade router escalates 45% of queries. What does that tell you and what would you do?**
It means nearly half of requests trigger a second (expensive) call, so you may be spending more than just using the strong model. Either the cheap tier is too weak for your traffic (pick a stronger cheap model) or the escalation threshold is too strict (loosen it) — and re-measure cost and quality.

**Q4 (gotcha). Over weeks, your router sends more and more traffic to the strong model until it's ~100%. What's this called and why does it happen?**
Routing collapse. Naive routers, especially under loose budgets, drift toward always choosing the "safest" strongest model, defeating the cost purpose. Fix by monitoring traffic share and retuning thresholds so cheaper models keep getting the queries they can handle.

**Q5 (gotcha). Why is deploying routing without a quality eval risky, and when might you avoid routing entirely?**
Without a quality measure you can't tell if cheaper models are degrading answers — routing becomes superstition. Avoid it (or delay it) for premium products where a single bad answer risks churn and the savings don't justify the quality risk, until you have data proving a safe downgrade path.

---

## Section 3 — Batching

### The problem: real-time pricing for work that isn't real-time

Not every LLM job needs an answer *right now*. Generating summaries for 100,000 documents overnight, grading a big evaluation set, classifying a backlog — these can wait minutes or hours. But if you send them as normal API calls, you pay full real-time price and hammer your **rate limits** (the cap on requests per minute a provider enforces).

**Batch APIs** are the fix. You submit a large collection of requests as one job; the provider processes them **asynchronously** (**asynchronous** = you don't wait for the result inline; you submit, then collect the results later) within a turnaround window — commonly up to 24 hours — and in exchange gives you a **50% discount** on both input and output tokens. Both major providers offer this.

### How a batch job works

The shape is the same across providers:

1. **Prepare a file** of requests, one per line, in **JSONL** (JSON Lines — one JSON object per line). Each line is a full request (model, messages, parameters) plus an ID you choose so you can match results back.
2. **Upload and submit** it to the batch endpoint. You get back a batch ID.
3. **Poll** for status (or wait) until it's done. (**Poll** = periodically ask "is it finished yet?")
4. **Download the results file**, also JSONL, and match each result to its request by the ID.

```
# One line of a batch input file (conceptual JSONL):
{"custom_id": "req-1", "method": "POST", "url": "/v1/chat/completions",
 "body": {"model": "...", "messages": [{"role": "user", "content": "Summarize doc 1"}]}}
{"custom_id": "req-2", "method": "POST", "url": "/v1/chat/completions",
 "body": {"model": "...", "messages": [{"role": "user", "content": "Summarize doc 2"}]}}
```

### When to use it (and when not)

Use batch when the work is **large and not latency-sensitive**: bulk summarization/classification, offline evaluation runs, dataset generation, embeddings for a whole corpus. Don't use it for anything a user is waiting on in real time — the whole point is you've traded immediacy for a discount.

> **Gotcha — the turnaround is a *ceiling*, not a promise of speed.** "Up to 24 hours" means it can take up to that long; it's often faster, but you must design for the possibility of the full window. Never put a batch call on a user's critical path.

> **Gotcha — batch and caching interact awkwardly.** Caching's speed benefit (faster first token) is meaningless for batch, and an explicit cache entry written during a batch job may well expire before related requests run. On the cost side, though, the batch discount can **stack** with cache-read discounts, producing very deep combined savings — so batching a workload with a cacheable stable prefix is a strong cost play even if the caching latency benefit doesn't apply.

> **Gotcha — you must reconcile results by ID.** Batch results don't necessarily come back in submission order, and some requests in the batch can fail while others succeed. Always match outputs to inputs by your `custom_id` and handle partial failures, rather than assuming a clean one-to-one ordering.

### Exercise 3 (hands-on)

1. Take 20 independent, non-urgent requests (e.g., summarize 20 short texts).
2. Write them into a JSONL file, one request per line, each with a unique `custom_id`.
3. Submit them to your provider's batch endpoint; record the returned batch ID.
4. Poll for completion, then download the results and **join them back to the inputs by `custom_id`**. Confirm all 20 matched and note any failures.
5. Compare the batch cost (50% off) against what 20 real-time calls would have cost, and note the actual turnaround time you observed.

### Interview questions — Section 3

**Q1 (conceptual). What do you trade for the batch API's discount, and what's the typical discount?**
You trade immediacy: requests are processed asynchronously within a turnaround window (commonly up to 24 hours) instead of in real time, in exchange for roughly a 50% discount on input and output tokens. It suits large, non-latency-sensitive workloads.

**Q2 (practical). Give two good use cases for batching and one where it's inappropriate.**
Good: bulk offline summarization/classification of a large corpus, and running a big offline evaluation set. Inappropriate: any interactive request a user is actively waiting on (e.g., a live chat reply), because the async turnaround can be far too slow for a real-time path.

**Q3 (practical). How do you reliably match batch outputs back to their inputs?**
By assigning each request a unique `custom_id` and joining results to inputs on that ID, since batch results may not return in submission order and some requests can fail independently. You should also handle partial failures rather than assume a clean one-to-one mapping.

**Q4 (gotcha). Your product feature calls the batch API and users complain it's slow. What's the design error?**
Putting a batch call on a user's critical path. The batch turnaround is a ceiling (up to ~24 hours) meant for offline work, not interactive responses — real-time requests should use the standard (streaming) API, and only defer non-urgent bulk work to batch.

**Q5 (gotcha). Does prompt caching help a batch job? Explain both the latency and cost angles.**
The latency benefit (faster first token) is irrelevant to batch, and a cache entry written mid-batch may expire before related requests run — so caching for speed doesn't apply. On cost, however, the batch discount can stack with cache-read discounts, so a cacheable stable prefix can still yield deep combined savings.

---

## Section 4 — Streaming UX

### The problem: a correct answer that feels slow

An LLM generates output one token at a time. If you wait for the *entire* response before showing anything, the user stares at a blank screen for the full generation time — which can be several seconds for a long answer. The answer is fine; the *experience* is bad. Streaming fixes the experience without changing the answer.

To reason about this you need three latency terms:

- **TTFT (Time To First Token):** the delay from sending the request to the first output token appearing. It's dominated by the **prefill** phase — the model must read and process the entire prompt before it can generate anything — so longer prompts mean higher TTFT.
- **TPOT (Time Per Output Token)**, also called **inter-token latency**: the average gap between each subsequent token after the first. Often reported as **tokens per second (TPS)**.
- **Total latency (end-to-end):** request to final token — roughly TTFT plus TPOT times the number of output tokens.

### Why streaming works: perceived vs. actual latency

**Streaming** means sending each token to the user's screen the moment it's generated, instead of waiting for the whole response. The key insight: streaming barely changes *total* latency, but it dramatically improves *perceived* latency. Users don't mind that the full answer takes 3 seconds as long as text starts appearing quickly — much like a conversation, where a pause before someone *starts* talking is far more jarring than pauses between their words. So **TTFT is the metric that shapes first impressions**, and streaming makes TTFT the thing the user actually feels.

(Contrast: in a **non-streaming** request, the client only sees the final output, so TTFT effectively collapses into total latency — the user waits for everything.)

The transport is usually **SSE (Server-Sent Events)** — a standard way for a server to push a stream of updates to the browser over one HTTP connection as they happen.

### Streaming UI patterns

Libraries make this easy. The Vercel AI SDK, for example, offers a server function to stream a model's output (`streamText`) and a client hook (`useChat`) that manages the incoming token stream and updates the UI as tokens arrive. Good streaming UX includes: showing tokens as they arrive (the classic "typing" effect), a loading indicator *before* the first token (covering TTFT), the ability to **cancel** a stream mid-generation (stop button), and graceful handling if the connection drops partway.

> **Gotcha — streaming hides high TTFT, it doesn't cure it.** If your prefill is slow (a huge prompt, a cold start), the user still waits before *any* token appears — and that pre-first-token pause is the most noticeable delay of all. Streaming helps only *after* the first token. To reduce TTFT itself, shorten the prompt, cache the prefix (Section 1), or use a faster model for that path.

> **Gotcha — you must handle partial and interrupted responses.** With streaming, the response arrives in pieces and can be cut off (user cancels, network drops). Your code must handle an incomplete answer gracefully — don't assume you'll always receive a complete, well-formed result the way a single blocking call would give you.

> **Gotcha — parsing structured output while streaming is tricky.** If you expect JSON, a half-streamed response isn't valid JSON yet. Either buffer until complete before parsing, or use a streaming-aware parser; naively parsing each partial chunk will error.

### Exercise 4 (hands-on)

1. Take a prompt that produces a fairly long answer. Call the model **without** streaming and measure the wall-clock time until you see the full answer.
2. Now call it **with** streaming and note when the *first* token appears (your rough TTFT) versus when the answer completes.
3. Write down the difference in *perceived* responsiveness between the two, even though total time is similar.
4. In a small UI (or pseudocode), add: a loading indicator shown until the first token, incremental rendering of tokens, and a cancel button that stops the stream.
5. Identify one change that would reduce the *TTFT* itself (not just mask it) for your prompt.

### Interview questions — Section 4

**Q1 (conceptual). Define TTFT, TPOT, and total latency, and say which one streaming most improves.**
TTFT is the time to the first output token (dominated by prompt prefill); TPOT (inter-token latency) is the average gap between subsequent tokens; total latency is request-to-final-token. Streaming most improves *perceived* responsiveness by surfacing TTFT — text appears quickly — even though it barely changes total latency.

**Q2 (conceptual). Why does streaming improve user experience if it doesn't make generation faster?**
Because it converts a long blank-screen wait into immediate, incremental feedback. Users tolerate a longer total time if output starts appearing quickly, similar to conversational turn-taking where the initial pause is the most noticeable — so reducing perceived latency matters as much as actual latency.

**Q3 (practical). A chat feature streams tokens but users still complain about a long pause before anything appears. What's happening and how do you fix it?**
High TTFT — the prefill (processing a large prompt) is slow, and streaming only helps after the first token. Fix the TTFT directly: shorten the prompt, cache the stable prefix, or use a faster model for that path; streaming alone can't hide a slow first token.

**Q4 (gotcha). What must your client code handle differently when consuming a streamed response versus a single blocking call?**
Partial and interrupted responses: the answer arrives in chunks and can be cancelled or cut off by a network drop, so the code must render incrementally and handle an incomplete result gracefully, rather than assuming one complete, well-formed payload.

**Q5 (gotcha). You need structured JSON output but you're streaming. What's the pitfall and the fix?**
A partially-streamed response isn't valid JSON, so parsing each chunk naively will error. Either buffer the stream until it's complete and then parse, or use a streaming-aware/incremental parser designed to handle partial structured output.

---

## Section 5 — Speculative Decoding

### The problem: generating one token at a time is inherently serial

An LLM generates text **autoregressively** — each new token requires a full forward pass through the entire (large) model, and you can't compute token N+1 until you have token N. For a big model, each of those passes is slow, and they happen strictly one after another. This serial bottleneck is a major reason long responses take a while.

This section is about *concept awareness*: you generally won't implement this yourself, but you should understand it, because it's why providers' models keep getting faster and because it comes up in interviews.

### The idea: guess ahead, then verify in parallel

**Speculative decoding** speeds up generation using two models:

- A small, fast **draft model** that *proposes* several tokens ahead in a quick guess.
- The large **target model** (the one you actually want answers from) that **verifies** all those proposed tokens *in a single parallel forward pass* — checking, in effect, "would I have produced these?"

Tokens the target model agrees with are accepted in one shot; at the first disagreement, that token and everything after it are thrown away and the target model's own token is used instead. Because verifying several tokens at once is much cheaper than generating them one by one, you get through the sequence faster — commonly a **2×–3× speedup**.

The most important property: speculative decoding is **lossless**. The final output has the *same* probability distribution as the target model generating normally — so the quality is identical to not using it. It's a pure speed optimization, not a quality trade-off. (This is unlike using a smaller model directly, which *would* change quality.)

### Why you rarely control it

Providers apply speculative decoding (and related techniques) inside their serving stack automatically; you typically can't toggle it and don't need to. Its main effect is on **TPOT** (the steady per-token generation speed) rather than TTFT — in fact, the extra verification step can slightly *increase* TTFT, because a little setup happens before the first token. There's a family of related methods (with names like Medusa and EAGLE) that vary how the "draft" is produced, but the core idea — draft cheaply, verify in parallel, stay lossless — is the same.

> **Gotcha — it speeds up per-token generation, not prefill.** Because speculative decoding accelerates the decoding phase, it helps most with long outputs. It does little for a request that's slow because of a huge *prompt* (that's a prefill/TTFT problem), and can even add a touch of TTFT overhead.

> **Gotcha — the speedup depends on how often the draft is right.** If the draft model's guesses are frequently rejected (a poor match to the target on your kind of text), few tokens get accepted per verification and the speedup shrinks. This is a concern for people who *build* serving systems; as an API user you simply benefit when it works.

> **Gotcha — don't confuse "lossless speedup" with "use a smaller model."** A common mix-up: speculative decoding uses a small draft model but still returns the *large* model's exact-quality output. Swapping in a small model *as your answer model* would be faster too but would change quality — a different, lossy trade-off.

### Exercise 5 (mostly conceptual)

1. In your own words, write the four-step loop of speculative decoding (draft proposes → target verifies in parallel → accept matching tokens → replace at first mismatch).
2. Explain in one sentence why the result is identical in quality to the target model alone.
3. For an app that sends *short* prompts but expects *long* answers, argue whether speculative decoding is likely to help, and why.
4. For an app dominated by *huge* prompts and *short* answers, argue the same — and name which optimization from earlier sections would help more.
5. Note one reason you, as an API consumer, generally don't need to configure this.

### Interview questions — Section 5

**Q1 (conceptual). Explain speculative decoding to someone who's never heard of it.**
A small, fast draft model guesses several upcoming tokens; the large target model checks all of them in one parallel pass, keeping the tokens it agrees with and correcting at the first disagreement. Since verifying many tokens at once is cheaper than generating them one at a time, generation speeds up (often 2–3×).

**Q2 (conceptual). Why is speculative decoding described as "lossless," and how does that differ from just using a smaller model?**
Lossless means the output has the same probability distribution as the target model generating normally, so quality is unchanged — the draft only proposes, the target still decides. Using a smaller model as your answer model would also be faster but would actually change (usually lower) the quality; that's a lossy trade-off, not lossless.

**Q3 (practical). Your app has short prompts but long outputs and feels slow to generate. Is speculative decoding relevant, and why?**
Yes — speculative decoding accelerates the per-token decoding phase, which dominates long outputs, so it directly targets this bottleneck. (You mostly benefit automatically through the provider rather than implementing it yourself.)

**Q4 (gotcha). Would speculative decoding fix a slow response caused by a very large prompt? Why or why not?**
Not really. A large prompt makes prefill (and thus TTFT) slow, and speculative decoding speeds up decoding, not prefill — it can even add slight TTFT overhead. The better fixes there are shortening/caching the prompt or using a faster model for that path.

**Q5 (gotcha). What determines how much speedup speculative decoding delivers?**
How often the draft model's proposed tokens are accepted by the target model. Frequent acceptance means many tokens confirmed per verification pass (big speedup); frequent rejection means few accepted (smaller speedup). This depends on how well the draft matches the target for your text.

---

## Section 6 — Applying the Optimizations

### The problem: knowing the techniques isn't the same as shipping them

The five techniques above each solve a specific problem. Applying them well means picking the *right ones for your bottleneck* and stacking them without breaking anything. This section walks a practical plan for taking an existing LLM feature and making it cheaper and faster — focusing on the two highest-leverage, easiest-to-add wins for most apps: **caching** and **routing**.

### Step 1 — Diagnose before optimizing

You can't optimize what you haven't measured. For a representative sample of real traffic, record: input and output token counts, cost per call, TTFT, and total latency. Then classify your bottleneck:

- **Cost dominated by repeated input tokens** (long stable prompts/documents/tools reused across calls) → **prompt caching** is your biggest lever.
- **Cost dominated by using an expensive model on easy queries** → **model routing**.
- **Latency: long blank wait before output** → **streaming** (and reduce TTFT via caching / shorter prompts).
- **Large volume of non-urgent work** → **batching**.
- **Slow per-token generation on long outputs** → mostly out of your hands (**speculative decoding** happens provider-side); pick a faster model if needed.

> **Gotcha — optimizing the wrong thing wastes effort.** If your prompts are short and unique, caching does nothing; if you already use a cheap model, routing does nothing. Match the technique to the measured bottleneck instead of adding all of them reflexively.

### Step 2 — Add caching (usually the first win)

Restructure prompts so stable content (system prompt, documents, tool definitions) is first and variable content (the user's input) is last. Enable caching (automatically, or with an explicit breakpoint at the end of the stable region). Then **verify hits** via the usage fields and measure the input-cost drop.

### Step 3 — Add routing (the second win)

Introduce a cheap model for the easy slice of traffic. Start with the simplest thing that works — a rule-based or lightweight-classifier router, or a cascade if you can't predict difficulty. Critically, gate this behind a **quality eval**: run both the routed setup and the all-strong-model setup on a fixed test set and confirm quality holds. Track routed traffic share, escalation rate, cost, and quality continuously.

> **Gotcha — measure quality *after* every optimization, not just cost and latency.** Both caching (via subtle prompt reordering) and routing (via cheaper models) can change outputs. Re-run your quality eval after each change; a cheaper, faster app that gives worse answers is a regression, not an optimization.

> **Gotcha — change one thing at a time.** If you add caching and routing simultaneously and quality drops, you won't know which caused it. Ship one optimization, measure, then add the next.

### Step 4 — Stack the rest where they fit

Layer streaming onto anything user-facing (near-free UX win), move genuinely offline bulk jobs to the batch API (stacking its discount with caching), and let the provider's speculative decoding help for free. The end state for a typical app: cached stable prefixes, routed model selection, streamed responses to users, and batched offline jobs — each targeting a different part of the cost/latency picture.

### Exercise 6 (hands-on) — the capstone

Take one real LLM feature you have (or a small one you build for this) and:

1. **Diagnose:** measure input/output tokens, cost, TTFT, and total latency on ~10 real calls, and name the dominant bottleneck.
2. **Cache:** reorder the prompt (stable first, variable last), enable caching, and verify cache hits in the usage fields. Record the new input cost.
3. **Route:** add a cheap model for the easy slice via a simple rule or cascade. Run a small quality eval comparing routed vs. all-strong on a fixed test set; record cost, quality, and (for cascade) escalation rate.
4. **Stream:** if it's user-facing, add token streaming with a pre-first-token loading indicator.
5. **Report:** write a short before/after summary — cost per call, TTFT, total latency, and quality — noting which optimization moved which number, and confirming quality didn't regress.

### Interview questions — Section 6

**Q1 (conceptual). Why should you diagnose before optimizing, and how does the diagnosis choose the technique?**
Because each technique targets a specific bottleneck, so optimizing the wrong thing wastes effort (caching does nothing for short unique prompts; routing does nothing if you're already cheap). Measuring token counts, cost, TTFT, and latency reveals whether the problem is repeated input (→ caching), expensive-model overuse (→ routing), blank-wait latency (→ streaming), or bulk volume (→ batching).

**Q2 (practical). For a doc-QA app with a long shared document and many questions, in what order would you apply optimizations and why?**
Caching first (the reused document is a huge stable prefix — the biggest cost lever), then streaming (surface answers quickly to users), then routing if many questions are easy enough for a cheaper model. Each targets a different part of the cost/latency profile, and caching is the clearest win here.

**Q3 (practical). How do you validate that an optimization didn't hurt your product?**
Re-run a fixed quality eval after each change and compare cost, latency, *and* quality against the pre-change baseline. A cheaper/faster app with degraded answers is a regression — quality must hold, so you gate optimizations on the eval, not just on the cost/latency numbers.

**Q4 (gotcha). Why change one optimization at a time?**
Because if you add several at once and quality or cost moves unexpectedly, you can't attribute the change to a specific cause. Shipping one optimization, measuring, then adding the next keeps each effect isolated and debuggable.

**Q5 (gotcha). Which of these optimizations do you *not* directly control, and what should you do about slow per-token generation instead?**
Speculative decoding — it runs provider-side and you generally can't toggle it. For slow per-token generation you can't fix directly, choose a faster model for that path, shorten outputs where possible, and use streaming so the generation that does happen feels responsive.

---

## Gotchas summary table

| # | Where | Gotcha | Why it bites | Fix / mindset |
|---|-------|--------|-------------|----------------|
| 1 | Caching | Variable data before the cache breakpoint | Cache misses every call | Stable content first, variable last |
| 2 | Caching | Caching the user message (explicit) | Only hits on identical messages | Cache system/docs/tools; leave user msg outside |
| 3 | Caching | Prompt under ~1,024 tokens | Caching never activates | Optimize elsewhere for short prompts |
| 4 | Caching | Assuming hits | Broken cache can cost *more* (write premium) | Verify via `cached_tokens`/`cache_read_input_tokens` |
| 5 | Routing | Escalation rate >~30% (cascade) | Two calls on many requests; worse than strong-only | Strengthen cheap tier or loosen threshold |
| 6 | Routing | Routing collapse toward strong model | Silently defeats cost savings | Monitor traffic share; retune thresholds |
| 7 | Routing | No quality eval | Silent quality damage; superstition | Gate routing on a quality eval; skip for premium risk |
| 8 | Batching | Treating "up to 24h" as fast | Turnaround is a ceiling | Never put batch on a user's critical path |
| 9 | Batching | Assuming ordered/complete results | Out-of-order returns, partial failures | Reconcile by `custom_id`; handle failures |
| 10 | Streaming | Expecting it to cure high TTFT | It only helps after the first token | Reduce TTFT: shorter prompt, cache prefix, faster model |
| 11 | Streaming | Assuming a complete response | Streams arrive partial / can be cut off | Render incrementally; handle interruptions |
| 12 | Streaming | Parsing partial JSON | Half-streamed output isn't valid JSON | Buffer until complete or use a streaming parser |
| 13 | Spec. decoding | Confusing it with using a small model | It returns the *large* model's exact quality (lossless) | Draft proposes, target decides — quality unchanged |
| 14 | Spec. decoding | Expecting it to fix slow prefill | It speeds decoding, not prefill (slight TTFT cost) | Use caching / faster model for prompt-bound latency |
| 15 | Applying | Optimizing the wrong bottleneck | Wasted effort, no gain | Diagnose first; match technique to the measured problem |
| 16 | Applying | Changing many things at once | Can't attribute effects | One optimization at a time; measure between |
| 17 | Applying | Tracking only cost/latency | Quality regressions slip through | Re-run a quality eval after each change |

---

## Quick reference card

**Prompt caching** — reuse computation on a stable prompt prefix.
- Golden rule: **stable content first, variable last** (prefix match).
- Automatic (OpenAI-style): no code, no write fee, opportunistic ~5–10 min, min ~1,024 tokens, read ~0.5×→0.1×. Explicit (Anthropic-style): `cache_control` breakpoint, write 1.25× (5-min) / 2× (1-hour), read 0.1× (90% off), up to 4 breakpoints, order tools→system→messages.
- Break-even: 1 hit (5-min) / 2 hits (1-hour). Verify via usage cached-token fields. Don't cache short/variable prefixes.

**Model routing** — cheap model for easy queries, strong for hard.
- Strategies: **rule-based** (heuristics), **classifier** (predict difficulty upfront, one call, needs labels), **cascade** (cheap first, escalate on low confidence — no double call unless escalated).
- RouteLLM-style results: ~95% quality using strong model ~26% of the time (~85% cost cut). Managed proxies: Martian, OpenRouter, LiteLLM.
- Track: traffic share, cost/query, quality, latency, **escalation rate** (>30% = problem). Watch for **routing collapse**. Never route without a quality eval.

**Batching** — async bulk for ~50% off.
- JSONL of requests (each with a `custom_id`) → submit → poll → download → reconcile by ID. Turnaround up to ~24h (a ceiling). For offline work only; never on a user's path. Discount **stacks** with cache reads.

**Streaming UX** — surface tokens as generated.
- **TTFT** (first token; prefill-dominated) shapes first impressions. **TPOT/ITL** (per-token). **Total latency** = TTFT + TPOT × output tokens.
- Streaming improves *perceived* latency, not total. Transport = **SSE**. Patterns: loading indicator before first token, incremental render, cancel button, handle drops. Streaming can't cure high TTFT — reduce the prompt / cache it / faster model.

**Speculative decoding** — lossless speed via draft + verify.
- Small **draft model** proposes tokens; large **target model** verifies them in parallel; accept matches, correct at first mismatch. **Lossless** (target's exact quality), ~2–3× faster. Speeds **decoding** (long outputs), not prefill. Provider-side; you rarely control it. ≠ using a small model (that's lossy).

**Applying** — diagnose → cache → route → stream → batch.
Measure tokens/cost/TTFT/latency, match technique to bottleneck, change one thing at a time, and re-run a **quality eval** after each change so a cheaper/faster app doesn't ship worse answers.

**Reference material:** Anthropic and OpenAI prompt-caching and batch-API documentation; the RouteLLM framework and writing on Martian/OpenRouter/LiteLLM-style routing; latency/streaming references on TTFT vs. total latency and the Vercel AI SDK; speculative-decoding papers and provider engineering posts.
