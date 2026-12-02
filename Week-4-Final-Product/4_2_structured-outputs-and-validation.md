# Structured Outputs & Validation: Making LLMs Return Reliable, Checkable Data

A complete beginner's tutorial. No prior knowledge assumed. Every term is defined the first time it appears.

---

## Hour 1 — Structured Outputs

### The problem, stated plainly

A large language model (an **LLM** — a big AI system, like the one behind ChatGPT, that generates text one word at a time) naturally produces free-form prose. If you ask "extract the person's name and age from this sentence," it might reply:

> "Sure! The name is Maria and she's 34 years old."

That's fine for a human to read, but useless for a program. Your code can't reliably pull "Maria" and "34" out of that friendly sentence, because next time the model might phrase it completely differently ("Maria, age 34," or "The individual referenced is Maria (34)."). Free-form text is unpredictable, and programs need predictable shapes.

A **structured output** is model output that follows a fixed, machine-readable shape you defined in advance — so your code always knows exactly where each piece of data is. The most common shape is **JSON** (JavaScript Object Notation), a simple text format for representing data as key–value pairs. The name/age example as JSON:

```json
{"name": "Maria", "age": 34}
```

Now your code can just read the `name` field and the `age` field. Predictable, every time.

### Three levels of "make it return JSON," worst to best

There's a progression here, and understanding *why* each step is better than the last is the whole point.

**Level 0 — Just ask nicely in the prompt.** A **prompt** is the text instruction you give the model. You could write "Reply only with JSON containing name and age." This sometimes works, but the model may add a chatty preamble ("Sure! Here's the JSON:"), wrap it in code fences, or produce slightly malformed JSON. You're hoping, not guaranteeing.

> **Gotcha:** Models love to wrap JSON in Markdown code fences (the triple-backtick blocks) or add explanatory text around it. If you naively feed the whole reply to a JSON parser (the code that reads JSON text into usable data), it will crash on the extra characters. Prompt-only JSON always needs defensive cleanup.

**Level 1 — JSON mode.** **JSON mode** is a setting offered by many LLM providers (the companies hosting models) that forces the model's output to be *syntactically valid JSON* — meaning the brackets, quotes, and commas are correct so it will parse without error. This removes the "malformed text" problem.

> **Gotcha:** JSON mode guarantees *valid JSON*, not *the JSON you wanted*. The model could return valid JSON with the wrong fields, missing fields, or nonsense values. Valid syntax ≠ correct content. You still need to check the contents (that's Hour 4's whole subject).

**Level 2 — Function calling / tool calling for structure.** This is the most reliable approach and deserves a careful explanation.

**Function calling** (also called **tool calling**) is a feature where you describe a function's expected inputs to the model — its parameters and their types — and the model responds with arguments that fit that description, as structured data. It was originally designed so a model could *call tools* (external functions like a weather lookup). But it has a second, extremely common use: you define a "function" that represents *the shape of data you want*, and the model fills in the arguments. You never actually run a function — you just harvest the structured arguments.

Why is this more reliable than JSON mode? Because you're not just asking for "some JSON" — you're giving the model a precise **schema** (a formal description of the expected structure: which fields exist, what type each is, which are required) and the provider constrains the output to match it. The shape is specified, not hoped for.

### Defining the shape: Pydantic

You need a way to *write down* the schema in your code. In Python, the standard tool is **Pydantic**.

**Pydantic** is a Python library for defining data shapes as classes and automatically validating that incoming data matches them. **Validation** means checking that data conforms to the rules you set (right fields, right types) and rejecting it if not. A **library** is reusable code someone else wrote that you install and use.

You define a shape by writing a class that inherits from Pydantic's `BaseModel`:

```python
from pydantic import BaseModel

class Person(BaseModel):
    name: str          # must be text
    age: int           # must be a whole number
```

Those `: str` and `: int` are **type hints** — annotations that state what type each field should be (`str` = string/text, `int` = integer/whole number). Pydantic reads them and enforces them. If you try to build a `Person` from data where `age` is `"thirty-four"` (text, not a number), Pydantic raises a **validation error** — a loud, catchable failure telling you exactly what was wrong.

The elegant part: Pydantic can automatically produce a **JSON Schema** (a standardized JSON description of your data shape) from your class. That JSON Schema is exactly what function calling needs. So your one Pydantic class becomes both the definition you code against *and* the schema you hand the model.

### Tying it together: the Instructor library

Doing this by hand — generate the schema, send it via function calling, parse the response, validate it — is repetitive. **Instructor** is a small library that wires Pydantic to LLM calls for you. You give it a Pydantic class as the desired `response_model`, and it handles building the schema, requesting structured output, and returning you a validated Python object of that class.

```python
import instructor
from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

client = instructor.from_openai(some_llm_client)   # wrap your normal client

person = client.chat.completions.create(
    response_model=Person,                          # <-- the key line
    messages=[{"role": "user",
               "content": "Maria is thirty-four years old."}],
)

print(person.name)   # "Maria"  — a real, typed Python object
print(person.age)    # 34
```

You get back a `Person` object, not a string you have to parse. If the model's output doesn't fit `Person`, Instructor catches the validation error.

> **Gotcha:** Field *names* and *descriptions* are prompts in disguise. The model reads them. A field named `x` tells the model nothing; a field named `full_legal_name` with a description "the person's complete legal name including surname" guides it strongly. Vague field names are a leading cause of "the structure is right but the values are wrong."

> **Gotcha:** Not every model or provider supports function calling or JSON mode. Before designing around it, confirm your specific model supports it — otherwise you're stuck at Level 0 with prompt-only JSON and defensive parsing.

### Hands-on exercise (Hour 1)

1. Install Pydantic and Instructor (`pip install pydantic instructor`).
2. Define a Pydantic model called `Recipe` with fields: `title` (str), `servings` (int), and `ingredients` (a list of strings — write it as `list[str]`).
3. Use Instructor with `response_model=Recipe` to ask a model to turn a plain sentence like "a simple 4-serving pasta with tomatoes, garlic, and basil" into a `Recipe` object.
4. Print `recipe.title`, `recipe.servings`, and loop over `recipe.ingredients`.
5. Now add a helpful `description` to the `servings` field ("number of people the recipe feeds") and observe how the class doubles as both your code contract and the model's instructions.

**Success looks like:** a real `Recipe` object with typed fields you can access directly, obtained without any manual JSON parsing.

### Interview questions (Hour 1)

**1. (Conceptual) What is a "structured output" and why do programs need it from LLMs?**
A structured output is model output in a fixed, machine-readable shape (commonly JSON) defined in advance, so code always knows where each piece of data is. Programs need it because LLMs naturally produce unpredictable free-form prose, which code can't reliably parse; a fixed structure makes the output programmatically usable every time.

**2. (Conceptual) Explain the difference between JSON mode and function calling for getting structured data.**
JSON mode forces the output to be *syntactically valid JSON* but doesn't constrain which fields or values appear. Function calling lets you supply a precise schema (fields, types, required-ness) that the provider constrains the output to match, so you get both valid syntax and the intended shape. Function calling is generally more reliable for a specific target structure.

**3. (Practical) When would you reach for Pydantic + Instructor instead of just asking the model for JSON in the prompt?**
Whenever reliability matters — i.e., almost always in production. Prompt-only JSON needs defensive cleanup and can silently drift in shape. Pydantic defines and enforces the exact shape, auto-generates the schema, and Instructor wires it to the model call and returns a validated typed object, eliminating manual parsing and catching mismatches loudly.

**4. (Practical) You control the field names in your schema. Why does that matter for output quality?**
The model reads the field names and descriptions as instructions. Descriptive names (`full_legal_name` with a clear description) guide the model to the right values; vague names (`x`) give it no guidance and are a leading cause of correctly-structured but wrong-valued output.

**5. (Gotcha) "JSON mode guarantees the model returns what I asked for." True or false, and why?**
False. JSON mode only guarantees *syntactically valid* JSON — correct brackets, quotes, commas so it parses. It does not guarantee the right fields, presence of required fields, or sensible values. You still must validate the contents separately.

---

## Hour 2 — NeMo Guardrails

### The problem it solves

Getting structured *data* out of a model (Hour 1) is one concern. A different concern is controlling the *conversation itself*: keeping the assistant on-topic, stopping it from answering things it shouldn't, and shaping how a dialog flows. This is the domain of **guardrails**.

A **guardrail** is a rule or check placed around an LLM to constrain what goes in or comes out — for example, "refuse to discuss competitors," "don't give medical advice," or "if the user is abusive, respond with a fixed safe message." Guardrails sit *between* the user and the model (and between the model and the user), inspecting and possibly altering or blocking messages.

**NeMo Guardrails** is an open-source toolkit for adding **programmable** guardrails to an LLM app. **Programmable** means you define the rules explicitly as configuration and code, rather than just hoping the model behaves. **Open-source** means the code is public and free to run and modify.

### The three ideas: rails, dialog flows, and fact-checking

NeMo organizes control around a few concepts. Understanding the *why* of each is what makes them stick.

**1. Rails.** A **rail** is a defined boundary on the conversation. NeMo distinguishes several kinds by *where* they act:
- **Input rails** check or transform the user's message *before* it reaches the model (e.g., detect and block an attempt to jailbreak the assistant).
- **Output rails** check or transform the model's response *before* it reaches the user (e.g., block a reply that leaked a secret or used banned language).
- **Dialog rails** steer *what the conversation is allowed to do* — which topics are in scope and how to respond to each.

*Why rails exist:* the model alone cannot be fully trusted to enforce policy, because a clever user can talk it into misbehaving. Rails enforce policy in *your* code, outside the model, where a user can't argue with it.

**2. Dialog flows.** A **dialog flow** is a defined path a conversation can take — a script of "if the user does X, the assistant does Y." NeMo lets you author these in a readable configuration format. The point is **predictability**: for important interactions (say, a refund request), you don't want the model improvising; you want a known sequence. Flows are defined using example phrasings called **canonical forms** — you give a few examples of how a user might express an intent (e.g., several ways of saying "I want a refund"), and NeMo maps real messages to that intent, then follows the flow you defined for it.

**3. Fact-checking.** A **hallucination** is a confident but false statement from the model. **Fact-checking** here means adding a rail that verifies the model's claims against a trusted source before showing them — for instance, checking a generated answer against the actual documents it was supposed to be based on, and blocking or flagging it if it isn't supported.

> **Gotcha:** Guardrails add **latency** (delay) and cost. Many rails work by making *additional* model calls (e.g., "ask a model whether this input is a jailbreak"). Each rail you add is another round-trip. Layering many rails can noticeably slow responses and multiply cost — add them deliberately, not reflexively.

> **Gotcha:** A guardrail can be too aggressive and block *legitimate* requests (a **false positive** — flagging something safe as unsafe). Overly broad rules frustrate real users. You must test rails against normal traffic, not just against the bad inputs you're trying to stop.

### Where NeMo Guardrails runs

NeMo uses configuration files that define your rails and flows, loaded at startup, wrapping your normal LLM calls. In practice you write a config describing your rails, point the toolkit at it, and route your calls through it so every message passes the rails on the way in and out.

> **Gotcha:** Guardrails defined in config are only as good as the cases you thought of. They are *rules*, not magic — an intent or attack you didn't anticipate simply won't be caught. Treat your rail set as a living thing you extend as you discover gaps, not a one-time setup.

### Hands-on exercise (Hour 2)

You'll design guardrails on paper first (the thinking is the lesson), then implement a minimal version.

1. Pick a simple assistant purpose, e.g., "a cooking helper that only discusses recipes and food."
2. Write down, in plain English, three rails: one **input** rail (what user messages to block or redirect — e.g., off-topic or abusive), one **dialog** rail (the one topic it's allowed to help with, and how it should decline everything else), and one **output** rail (something it must never say).
3. Install NeMo Guardrails (`pip install nemoguardrails`) and create a minimal config that implements at least your dialog rail: define a canonical form for "ask about cooking" and a flow that answers it, plus a fallback that politely declines off-topic requests.
4. Test it with three messages: an on-topic one, an off-topic one, and a borderline one.
5. Note the borderline case — did your rail handle it as intended, or was it a false positive/negative? Write down how you'd adjust.

**Success looks like:** a config where on-topic messages get answered and off-topic ones get declined by *your rule*, plus a written observation about a borderline case and how you'd tune the rail.

### Interview questions (Hour 2)

**1. (Conceptual) What is a guardrail, and why enforce policy in a guardrail rather than just in the prompt?**
A guardrail is a rule or check placed around an LLM to constrain inputs or outputs. Enforcing policy in a guardrail (in your code, outside the model) is more reliable than a prompt instruction because a determined user can talk the model into ignoring prompt instructions, but they can't argue with a hard rule that runs outside the model.

**2. (Conceptual) Explain input rails, output rails, and dialog rails.**
Input rails inspect/transform the user's message before it reaches the model (e.g., block a jailbreak attempt). Output rails inspect/transform the model's reply before it reaches the user (e.g., block leaked secrets or banned language). Dialog rails steer what the conversation is allowed to do — which topics are in scope and how to respond to each.

**3. (Practical) When would you use a dialog flow instead of letting the model respond freely?**
For important, policy-sensitive interactions where predictability matters more than flexibility — e.g., a refund process or a safety-critical decline. A scripted flow gives a known, repeatable sequence instead of the model improvising, reducing the risk of an off-policy or inconsistent response.

**4. (Practical) What is fact-checking as a guardrail, and when is it worth the cost?**
It's a rail that verifies the model's claims against a trusted source (e.g., the source documents an answer should be grounded in) and blocks or flags unsupported claims. It's worth the cost when hallucinated facts are dangerous or reputationally costly (medical, legal, financial), where the extra latency/expense is justified by the risk it mitigates.

**5. (Gotcha) A team adds ten guardrails and users complain the assistant is slow and sometimes refuses valid requests. Diagnose both problems.**
Slowness: many rails make additional model calls, so each rail is another round-trip; ten rails can multiply latency and cost — the fix is to prune to the rails that matter. Over-refusal: rails that are too broad cause false positives (blocking safe requests); the fix is to test rails against normal traffic and tighten the rules so they catch the bad cases without snagging legitimate ones.

---

## Hour 3 — Guardrails AI

### The problem it solves, and how it frames it differently

The previous hour controlled *conversations*. This hour controls *outputs* — specifically, validating and correcting what the model produces so it meets your requirements. **Guardrails AI** is an open-source framework focused on this: you declare what a valid output must look like, and it checks each output against those requirements, optionally fixing or re-requesting when the output fails.

Note the naming overlap with the previous hour's concept — "guardrails" is a general idea; "Guardrails AI" is one specific framework. Both put rules around a model, but this one is centered on **output validation**.

### Validators: the core unit

A **validator** is a single reusable check applied to an output. Examples: "is this a valid email address," "does this text contain no profanity," "is this value within a numeric range," "is this claim supported by the provided source." Guardrails AI ships many pre-built validators and lets you write your own. You compose several validators to define "valid" for your use case.

Each validator, when it fails, can trigger an **on-fail action** — what to do when the check fails. Common actions:
- **noop** — record the failure but pass the value through unchanged.
- **filter/refrain** — remove the offending part or return nothing.
- **fix** — automatically correct it if possible.
- **reask** — send the failure back to the model and ask it to try again.
- **exception** — raise a loud error and stop.

*Why on-fail actions matter:* different failures deserve different responses. A minor formatting slip might warrant `fix`; a safety violation warrants `exception` or `refrain`; a subtly wrong answer might warrant `reask`. You choose per validator.

> **Gotcha:** `reask` is powerful but not free or infinite. Each re-ask is another model call (more latency, more cost), and there's no guarantee the retry succeeds — it might fail the same way. Always set a maximum number of re-asks so a stubborn failure doesn't loop forever burning money.

### The RAIL spec

**RAIL** stands for **Reliable AI markup Language**. A **spec** (specification) is a formal document describing exactly what something should be. The **RAIL spec** is a way to declare, in a structured markup format, the expected output shape *and* the validators that apply to it — the schema and the rules together in one place.

*Why a dedicated spec exists:* it separates "what a valid output is" from your application code, making the requirements explicit, reviewable, and reusable. (Guardrails AI also lets you define the same thing directly in Python using Pydantic models, which you met in Hour 1 — so you're not forced to learn a new markup language if you'd rather stay in code. Both routes describe the same thing: a shape plus its validators.)

### Hallucination checks

A **hallucination** is a confident but false model statement. Guardrails AI provides validators aimed at catching these — for example, checking whether each statement in an answer is actually **grounded** (supported) by a provided source text, and flagging or removing statements that aren't. This is the output-validation counterpart to the fact-checking rail from the previous hour.

> **Gotcha:** A hallucination check that compares the answer to a source can only catch claims *about that source*. It cannot verify claims about the wider world it has no source for. It reduces unsupported-answer risk within a known context; it does not make the model universally truthful. Know the boundary of what your validator actually checks.

> **Gotcha:** Validators that use a model to judge (e.g., "is this grounded?") inherit that model's fallibility — they can wrongly pass a bad output or wrongly fail a good one. Layered, model-based validators are still probabilistic, not guarantees.

### Hands-on exercise (Hour 3)

1. Install Guardrails AI (`pip install guardrails-ai`).
2. Define a required output shape for a small task — e.g., a product review summary with a `sentiment` field that must be exactly one of "positive", "negative", or "neutral", and a `summary` field that must be under, say, 200 characters. Use the Pydantic-based route from Hour 1 if you prefer code over markup.
3. Attach a validator to `sentiment` that only allows those three values, with on-fail action `reask` and a max re-ask limit of 2.
4. Run it on a couple of real review texts and confirm the output conforms.
5. Deliberately loosen the prompt so the model is tempted to return something outside the allowed set, and watch the validator + `reask` react. Record how many re-asks it took (and confirm it stopped at your limit).

**Success looks like:** outputs that always land in your allowed `sentiment` set, a working `reask` with a hard cap you observed in action, and an understanding of which failures you'd instead handle with `fix` or `exception`.

### Interview questions (Hour 3)

**1. (Conceptual) What is a validator, and what is an on-fail action?**
A validator is a single reusable check applied to a model's output (e.g., valid email, no profanity, value in range, claim grounded in a source). An on-fail action defines what happens when that check fails — options include noop (pass through), filter/refrain (remove/return nothing), fix (auto-correct), reask (ask the model again), and exception (raise an error). You choose the action per validator based on how the failure should be handled.

**2. (Conceptual) What is the RAIL spec and what problem does it address?**
RAIL (Reliable AI markup Language) is a structured way to declare the expected output shape together with the validators that apply to it, in one place. It separates the definition of "what a valid output is" from application code, making requirements explicit, reviewable, and reusable. The same thing can also be expressed with Pydantic models in Python.

**3. (Practical) When would you set the on-fail action to `reask` versus `exception` versus `fix`?**
Use `fix` for minor, safely-correctable issues (e.g., formatting). Use `reask` when the content is wrong but the model plausibly can produce a correct version on retry (with a max-retry cap). Use `exception` for serious violations (e.g., safety) where you'd rather stop hard than pass questionable output downstream.

**4. (Practical) You add a hallucination/grounding validator. What can it actually guarantee, and what can it not?**
It can check whether statements are supported by a *provided source*, reducing unsupported claims within that known context. It cannot verify claims about the wider world for which no source is given, and — being model-based — it can itself err. It lowers risk within a context; it doesn't make the model universally truthful.

**5. (Gotcha) Your app occasionally hangs and racks up cost on certain inputs after adding validators. What's the likely cause and fix?**
Likely an unbounded `reask` loop: each re-ask is another model call, and a stubborn failure keeps retrying, adding latency and cost. Fix it by setting a maximum number of re-asks so the process gives up (or falls back to a safe default / exception) instead of looping indefinitely.

---

## Hour 4 — Validation Patterns

### The goal: assemble the pieces into reliable patterns

The earlier hours introduced tools. This hour is about the reusable *patterns* that make LLM output trustworthy in practice — patterns you can apply with any of the tools above, or with plain Pydantic and a little of your own code (**custom validators** — validation checks you write yourself for rules no pre-built validator covers). Three patterns matter most: output schemas, retry-on-fail, and classifier filters.

### Pattern 1 — Output schema (define, then enforce)

*Problem:* without a declared shape, every output is a surprise your code must defensively handle.

*Pattern:* define the exact expected structure as a **schema** (a formal description of fields, types, and which are required) — in Python, a Pydantic model — and enforce it on every output. This is the foundation the other two patterns build on. A schema does two jobs at once: it *documents* what you expect, and it *rejects* anything that doesn't match.

Make schemas as *tight* as the domain allows. Prefer constrained types over loose ones:

```python
from pydantic import BaseModel, Field
from typing import Literal

class Ticket(BaseModel):
    priority: Literal["low", "medium", "high"]     # only these three allowed
    summary: str = Field(max_length=200)           # bounded length
    estimated_hours: float = Field(ge=0, le=1000)  # must be 0..1000
```

`Literal[...]` restricts a field to an exact set of allowed values. `Field(...)` adds constraints like maximum length or numeric bounds (`ge` = greater-or-equal, `le` = less-or-equal). The tighter the schema, the more nonsense it catches automatically.

> **Gotcha:** A loose schema gives false confidence. If `priority` is just `str`, the model can return `"kind of urgent"` and pass validation — the field is "valid text" but useless. Tighten types to the real allowed set; that's where schemas earn their keep.

### Pattern 2 — Retry-on-fail

*Problem:* because models are **non-deterministic** (the same input can yield different outputs), a single call might produce an output that fails your schema even when the model is generally capable of getting it right.

*Pattern:* when validation fails, **retry** — call the model again, ideally telling it *what was wrong* so it can correct. Feeding the error back is important: "your previous answer failed because `priority` must be one of low/medium/high; you returned 'urgent'" gives the model a real chance to fix it, versus a blind retry that may repeat the mistake.

The essential structure:

```python
MAX_ATTEMPTS = 3
for attempt in range(MAX_ATTEMPTS):
    raw = call_model(prompt)
    try:
        result = Ticket.model_validate_json(raw)   # enforce the schema
        break                                        # success -> stop
    except ValidationError as e:
        prompt = add_error_feedback(prompt, e)       # tell it what was wrong
else:
    handle_giving_up()                               # ran out of attempts
```

> **Gotcha:** *Always* cap the number of retries. Uncapped retry-on-fail is the single most expensive mistake in this whole area: a systematically impossible request (e.g., asking for a field the model can never satisfy) will loop until you notice the bill. A `for` loop with a fixed limit, plus a defined give-up path, is mandatory.

> **Gotcha:** Retrying without feeding back the error often just reproduces the same failure, wasting every attempt. If you retry, include the specific validation error in the next prompt.

### Pattern 3 — Classifier filters

*Problem:* some checks aren't about *shape* but about *category* — "is this message toxic?", "is this request off-topic?", "is this input actually a question we handle?". You can't express those as a type.

*Pattern:* a **classifier** is a component that sorts an input into categories (e.g., toxic / not-toxic). A **classifier filter** places a classifier *in front of* your main LLM (as a gate on inputs) or *after* it (as a gate on outputs), letting through only what passes. The classifier can be a small dedicated model, a rule, or even the LLM itself asked a yes/no question.

*Why a separate classifier instead of one big prompt:* separating the *decision to proceed* from the *main work* makes each part simpler, cheaper to run, easier to test, and easier to reason about. A tiny, fast classifier can reject bad input before you spend a large, slow model call on it.

> **Gotcha:** Every classifier has **false positives** (flagging good things as bad) and **false negatives** (missing bad things). There's a trade-off: tune it strict and you block legitimate users; tune it loose and bad input slips through. Decide *which error is worse for your use case* and tune accordingly — and measure both rates on real data rather than assuming.

### Putting the three together

A robust output pipeline typically layers all three: a **classifier filter** gates the input, the main model produces an output constrained to a tight **output schema**, and **retry-on-fail** (with feedback and a hard cap) recovers from the occasional non-conforming result — falling back to a safe default if retries are exhausted.

> **Gotcha:** More layers mean more latency and cost and more places for a **false positive** to wrongly block a good request. Add each layer because a real failure mode justifies it, and measure the effect. Reliability is a balance, not "maximum guardrails."

### Hands-on exercise (Hour 4)

Build one small end-to-end validated pipeline combining all three patterns:

1. **Schema:** define a tight Pydantic model for a support-ticket extraction task, using `Literal` for a category field and `Field` constraints for at least one bounded value (as in the `Ticket` example).
2. **Classifier filter:** before calling the main model, add a simple gate that decides whether the incoming message is even a support request (a yes/no LLM question or a keyword rule is fine). Reject non-support messages early with a fixed response.
3. **Retry-on-fail:** wrap the main extraction in a capped loop (max 3) that validates against your schema and, on failure, re-prompts *with the specific validation error included*. Define what happens if all attempts fail (e.g., return a safe default and flag for human review).
4. Run it on: a normal ticket, an off-topic message, and a message crafted to make the model return an invalid category.
5. Confirm each path behaves: off-topic gets filtered, the invalid-category case triggers retries and either recovers or hits your give-up path, and the normal case returns a clean validated object.

**Success looks like:** one pipeline where inputs are gated, outputs are schema-enforced, failures retry with feedback under a hard cap, and every failure mode has a defined, safe outcome.

### Interview questions (Hour 4)

**1. (Conceptual) Why is a tight output schema better than a loose one, given both may "pass validation"?**
A loose schema (e.g., a plain `str` field) accepts useless-but-technically-valid values like `"kind of urgent"`, giving false confidence. A tight schema (e.g., `Literal["low","medium","high"]` or a bounded number) rejects nonsense automatically, so validation actually enforces the real allowed set rather than merely confirming the value is text.

**2. (Conceptual) Explain the retry-on-fail pattern and why feeding back the error matters.**
Because models are non-deterministic, one call may produce a non-conforming output even when the model can get it right. Retry-on-fail re-calls the model on validation failure. Feeding back the specific error ("priority must be low/medium/high; you returned 'urgent'") lets the model correct the actual mistake; a blind retry often just reproduces the same failure and wastes the attempt.

**3. (Practical) When would you add a classifier filter in front of your main model rather than handling everything in one prompt?**
When you need a category decision (toxic/not, on-topic/off-topic, handled/not-handled) separate from the main work. A small, fast, cheap classifier can reject bad input before spending a large, slow model call, and separating the gate from the work makes each part simpler to test and reason about.

**4. (Practical) How do you decide how strict to tune a classifier filter?**
By deciding which error is worse for your use case: false positives (blocking legitimate users) or false negatives (letting bad input through). Tune strictness toward avoiding the costlier error, and measure both rates on real data rather than guessing — the right setting is a domain trade-off, not a universal default.

**5. (Gotcha) What is the single most dangerous mistake in retry-on-fail, and how do you prevent it?**
Uncapped retries. A systematically impossible request will loop indefinitely, burning latency and money until someone notices. Prevent it with a hard maximum attempt count and a defined give-up path (safe default, human escalation, or explicit failure) so the loop always terminates.

---

## Gotchas summary table

| # | Gotcha | Why it bites | What to do |
|---|--------|--------------|------------|
| 1 | Models wrap JSON in code fences / prose | Naive JSON parsing crashes on the extra characters | Use JSON mode or function calling; clean defensively if prompt-only |
| 2 | "Valid JSON" ≠ "correct JSON" | JSON mode guarantees syntax, not fields or values | Validate contents against a schema separately |
| 3 | Vague field names | The model reads names/descriptions as instructions | Use descriptive field names with clear descriptions |
| 4 | Assuming every model supports function calling | Some don't; you're stuck at prompt-only JSON | Confirm your specific model's capabilities first |
| 5 | Too many conversation guardrails | Each rail can be an extra model call → slow + costly | Add rails deliberately; prune to the ones that matter |
| 6 | Over-aggressive guardrails | False positives block legitimate users | Test rails against normal traffic, not just bad inputs |
| 7 | Rails only catch cases you anticipated | Rules aren't magic; unknown attacks slip through | Treat the rail set as living; extend as gaps appear |
| 8 | Unbounded `reask` / retry loops | Each retry is a paid call; loops burn money | Always set a hard max-attempts cap + give-up path |
| 9 | Blind retries without error feedback | Model repeats the same mistake | Include the specific validation error in the retry prompt |
| 10 | Grounding/hallucination check overreach | Only verifies claims about the provided source | Know its boundary; it's not universal truthfulness |
| 11 | Loose schemas | Useless values pass as "valid" | Use `Literal`, length/number constraints — tighten types |
| 12 | Model-based validators treated as guarantees | They're probabilistic and can err both ways | Treat as strong signals; measure error rates on real data |

## Quick reference card

**Structured-output vocabulary**
- **Structured output** — model output in a fixed machine-readable shape (usually JSON).
- **JSON** — a text format of key–value pairs, e.g. `{"name": "Maria", "age": 34}`.
- **Schema** — a formal description of the expected structure (fields, types, required-ness).
- **JSON mode** — provider setting forcing syntactically valid JSON (not correct content).
- **Function/tool calling** — supply a schema; provider constrains output to match it; most reliable for a target shape.
- **Pydantic** — Python library to define data shapes as classes and validate against them.
- **Instructor** — library wiring Pydantic to LLM calls; returns a validated typed object via `response_model`.

**Guardrail vocabulary**
- **Guardrail** — a rule/check around an LLM constraining inputs or outputs.
- **Input / output / dialog rails** — checks before the model / before the user / on conversation scope.
- **Dialog flow** — a scripted "if user does X, assistant does Y" path for predictability.
- **Validator** — a single reusable output check; has an **on-fail action** (noop / filter / fix / reask / exception).
- **RAIL spec** — declarative markup pairing an output shape with its validators (Pydantic is the code alternative).
- **Hallucination** — a confident but false statement; **grounding** checks support against a provided source only.

**The three validation patterns**
1. **Output schema** — define the exact shape and enforce it; make types as tight as the domain allows (`Literal`, `Field` bounds).
2. **Retry-on-fail** — on validation failure, re-prompt *with the error included*; **always cap attempts** and define a give-up path.
3. **Classifier filter** — a category gate (toxic? on-topic?) before or after the main model; tune strictness by which error (false positive vs false negative) is worse.

**Golden rules**
1. Prefer function calling with a Pydantic schema over hoping the prompt returns JSON.
2. Valid syntax is not correct content — always check the contents.
3. Field names and descriptions are instructions; write them for the model.
4. Cap every retry and re-ask loop; feed the error back on retry.
5. Add each guardrail/validator/layer because a real failure mode justifies it — then measure latency, cost, and false-positive rate.
6. Tighten schemas: constrained types catch nonsense that loose types wave through.
