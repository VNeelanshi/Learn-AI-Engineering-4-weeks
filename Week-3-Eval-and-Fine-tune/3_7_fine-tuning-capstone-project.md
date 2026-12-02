# A Fine-Tuning Capstone: Scope, Eval, Baseline, Train, Compare, and Write It Up

A hands-on beginner's guide. No prior knowledge assumed. Every term is defined the first time it appears. Roughly 70% explanation, 30% practice — each section ends with an exercise, and every section closes with five interview questions and answers.

A few definitions to anchor us:

- **LLM (Large Language Model):** a program (like GPT, Claude, Llama, or Qwen) that takes text in and produces text out.
- **Prompting:** improving results by changing the text instructions you send, without changing the model.
- **RAG (Retrieval-Augmented Generation):** before the model answers, a search step fetches relevant documents from a collection and inserts them into the prompt, so the model can look facts up instead of memorizing them.
- **Fine-tuning:** continuing to train a model on your own examples so its behavior shifts to fit your task — this permanently changes the model's internal numbers.

This guide is a complete, end-to-end project: choose a task, build a trustworthy way to measure success, establish a "before" picture, fine-tune a small model while tracking the experiment, compare everything on cost/latency/accuracy, and communicate the result. It ties the whole discipline together.

---

## Section 1 — Project Scoping

### The problem: most fine-tuning projects fail at task selection, not technique

The single biggest predictor of whether a fine-tuning project succeeds isn't your hyperparameters or your GPU — it's whether you picked a task that fine-tuning can actually help with. People burn weeks fine-tuning a model for a job that prompting would have solved, or for a job fine-tuning fundamentally can't do. So the first hour of any real project is scoping: defining a *narrow* task where fine-tuning has a genuine shot, and defining, up front, what success even means.

### The question that gates everything: facts or behavior?

Fine-tuning is good at changing a model's *behavior* — its style, tone, output format, or a narrow, repetitive skill. It is *not* good at teaching a model new *facts* or *knowledge*. That's a job for RAG (look the facts up) or for putting the information directly in the prompt. So before scoping a fine-tuning task, ask: does this need new behavior (→ fine-tuning is plausible) or new knowledge (→ not fine-tuning)?

### What makes a good fine-tuning candidate

A task is a strong candidate when it is:

- **Narrow and well-defined.** One job, done consistently — e.g., "classify support tickets into these 8 categories," "rewrite text into our house style," "extract these 5 fields as JSON." Not "be a great general assistant."
- **Behavior/format/style, not knowledge.** Something you'd teach by *showing many examples*, where the "right answer" is about *how* to respond, not *what facts* to recall.
- **Stable.** The correct behavior doesn't change week to week (otherwise you'd retrain constantly — a sign you want RAG).
- **High-volume, or cost-sensitive.** If you'll run it a lot, a fine-tuned small model that replaces a long prompt on a big model saves real money.
- **Backed by data you can get.** You need training examples. If you can't obtain or create them, the project is dead before it starts.
- **Learnable but not yet solved by prompting.** If a good prompt on an existing model already nails it, you don't need to fine-tune.

Poor candidates: broad open-ended assistance, knowledge-heavy Q&A over changing documents (use RAG), anything with no measurable notion of "correct," and tiny-volume tasks where the engineering cost dwarfs the savings.

### Define success before you build anything

Scoping isn't done until you've written down the **success metric** and a **target**. A metric is the number you'll optimize (e.g., "percent of outputs that are valid JSON with all fields correct," or "judge-rated correctness"). A target is the bar (e.g., "beat the base model by 10 points," or "match the big model at a tenth of the cost"). Without this, you can't tell success from a placebo later.

> **Gotcha — "make it better" is not a scope.** If you can't state the metric and target in one sentence, you haven't scoped the project — you've written a wish. Vague goals guarantee you won't be able to prove the project worked.

> **Gotcha — scope creep kills fine-tuning projects.** The narrow task quietly grows ("and also handle refunds, and also multi-language..."). Each addition dilutes the training signal and makes the model worse at everything. Freeze the scope; ship the narrow win first.

> **Gotcha — check that prompting doesn't already solve it.** Before committing to fine-tuning, spend an hour trying hard prompts on an existing model. If a good prompt already hits your target, fine-tuning is wasted effort. (This is exactly what the baseline runs later will confirm with data.)

### Exercise 1 (hands-on, no code)

Write a one-page project scope containing:

1. **The task**, in one sentence, narrow and concrete.
2. **Facts or behavior?** — justify why it's a behavior/format/style task (or reconsider).
3. **Success metric and target** — the one number you'll optimize and the bar you must clear.
4. **Data source** — where the training examples come from and roughly how many you can get.
5. **Definition of done** — what result would make you say "ship it" vs. "not worth it."
6. **One sentence on why prompting alone probably isn't enough** (a hypothesis you'll test with baselines).

### Interview questions — Section 1

**Q1 (conceptual). What's the first question to ask when scoping a fine-tuning task, and how does the answer gate the project?**
"Does this need new behavior or new knowledge?" Fine-tuning changes behavior (style, format, a narrow skill) but doesn't reliably teach facts; if the task is knowledge-heavy, you route to RAG or prompt-injected context instead of fine-tuning. Only behavior/format/style tasks are viable candidates.

**Q2 (conceptual). List the properties of a strong fine-tuning candidate task.**
Narrow and well-defined; about behavior/format/style rather than knowledge; stable over time; high-volume or cost-sensitive; backed by obtainable training data; and learnable but not already solved by good prompting. Missing any of these is a warning sign.

**Q3 (practical). A stakeholder wants to fine-tune a model to "answer questions about our constantly-updated product catalog." Good fit? What do you recommend?**
Poor fit — it's knowledge-heavy and the data changes constantly, so a fine-tuned model would be stale immediately and need endless retraining. Recommend RAG (retrieve current catalog entries into the prompt), reserving fine-tuning for any stable *behavior* like response format or tone.

**Q4 (gotcha). Why insist on a written success metric and target before any work begins?**
Because without them you can't distinguish real improvement from a placebo, and you'll have no objective way to decide whether to ship. A one-sentence metric-and-target turns "make it better" (a wish) into a testable project with a clear finish line.

**Q5 (gotcha). Your narrow task keeps accumulating extra requirements as stakeholders weigh in. What's the risk and the fix?**
Scope creep dilutes the training signal, making the model mediocre at many things instead of excellent at one. Freeze the scope to the original narrow task, ship that win first, and treat additions as separate future projects.

---

## Section 2 — Building a Real Eval Suite (100+ Items with a Judge)

### The problem: you can't claim an improvement you can't measure

Every later step — baselines, fine-tuning, the final comparison — is meaningless without a trustworthy way to score outputs. An **eval (evaluation)** is a repeatable, automated test: a fixed set of inputs, a way to run each model on them, and a scoring method. This section builds a *real* one — big enough for signal and rigorous enough to trust.

Why "100+ items"? Because tiny eval sets are noisy: on 10 items, a 2-point difference between models could be pure chance. A hundred-plus items gives you enough signal that differences start to mean something. (For genuine statistical confidence you'd also compute error bars, covered in Section 5.)

### Composition: cover the real distribution, including the hard parts

A **golden set** (your curated eval dataset) should mirror the real distribution of inputs *and* deliberately probe failure modes. A good mix:

- **Happy-path cases (~50%)** — the common, straightforward inputs the system must nail.
- **Edge cases (~30%)** — unusual phrasings, multi-part inputs, boundary conditions.
- **Adversarial / negative cases (~20%)** — inputs designed to trip the model, including ones where the correct behavior is to refuse or say "I can't do that."

> **Gotcha — an all-happy-path eval passes ~100% and teaches you nothing.** If every item is easy, every model looks great and you learn nothing about where they fail. The edge and adversarial cases are where fine-tuning's value (or lack of it) actually shows up. Deliberately include cases you expect to be hard.

Each item stores the `input`, the `ideal_output` or acceptance `criteria`, and a `category` tag (so you can see *which kinds* of inputs each model fails).

### Two kinds of grader

Match the scoring method to what you're measuring:

- **Deterministic assertions** for objective properties: is it valid JSON? Are the required fields present? Is it under N words? Does it contain a refusal on an impossible request? These are code-based, cheap, and perfectly reliable — prefer them wherever the criterion is objective.
- **LLM-as-a-judge** for fuzzy qualities (correctness of a free-text answer, tone, helpfulness). **LLM-as-a-judge** means using another model to grade an output against a **rubric** (an explicit description of what earns each score). Keep the rubric tight and the scale binary or few-level (pass/fail), because wide 1–10 scales are inconsistent.

### Making the judge trustworthy

A judge is itself a fallible model, so its scores are worthless until you've shown it agrees with humans. **Calibrate** it:

1. Human-label a sample of ~20 outputs (pass/fail) using the same rubric.
2. Run the judge on the same items.
3. Measure **agreement** between judge and human. A simple check is what fraction match, but prefer a chance-corrected measure like **Cohen's kappa** (which subtracts out agreement you'd get by luck; 1.0 is perfect, 0 is chance). Aim for substantial agreement before trusting the judge.
4. If agreement is poor, revise the rubric and repeat.

> **Gotcha — a model should never judge its own family.** If you'll test a GPT-based model, don't use a GPT model as the judge — models exhibit **self-preference bias**, rating their own family's outputs higher. Use a judge from a *different* family, and set its temperature (randomness knob) to 0 for consistency.

> **Gotcha — never let eval data leak into training.** The eval set must contain examples the model never trained on; otherwise you're measuring memorization, not skill. Keep the eval set strictly separate and version-controlled, and don't reuse training examples in it.

> **Gotcha — freeze the judge and eval once you start comparing.** If you change the judge model or edit the eval items midway, scores shift for reasons unrelated to the models you're testing, and comparisons become invalid. Pin them.

### The harness

The **harness** is the code that runs the whole eval with one command: it takes any model, runs it on every eval item, applies the graders, and produces per-item results plus aggregate scores. Building it *model-agnostic* (so you can point it at any model) is what makes the baseline runs in Section 3 a matter of flipping a setting. Version-control the harness, the eval dataset, and the results together.

### Exercise 2 (hands-on)

1. Build a **100-item** eval set for your scoped task: ~50 happy-path, ~30 edge, ~20 adversarial. Store `input`, `ideal_output`/`criteria`, and `category` for each. Version-control it.
2. Write a **deterministic grader** for any objective properties (format, required fields, refusals).
3. Write an **LLM-as-a-judge grader** with a tight binary rubric, using a judge model from a different family than the models you'll test, at temperature 0.
4. **Calibrate the judge**: human-label 20 items, run the judge, and report the agreement (percent and, ideally, Cohen's kappa). Revise the rubric if agreement is weak.
5. Wrap it in a harness you can run with one command against an arbitrary model.

### Interview questions — Section 2

**Q1 (conceptual). Why build a 100+ item eval rather than testing on a handful of examples?**
Because small eval sets are statistically noisy — a small gap between models on ten items could be chance. A hundred-plus items provides enough signal for differences to be meaningful, and lets you break results down by category to see where each model fails.

**Q2 (practical). When would you use a deterministic grader versus an LLM-as-a-judge?**
Deterministic for objective, checkable properties (valid JSON, required fields, length, presence of a refusal) — cheap and perfectly reliable. LLM-as-a-judge for fuzzy qualities (free-text correctness, tone, helpfulness) that no rule captures, using a tight rubric and a binary/few-level scale.

**Q3 (practical). How do you make an LLM judge trustworthy before relying on it?**
Calibrate it: human-label a sample with the same rubric, run the judge on those items, and measure agreement (ideally a chance-corrected metric like Cohen's kappa). Iterate the rubric until agreement is substantial, use a judge from a different model family than what's being tested, and fix its temperature to 0.

**Q4 (gotcha). Why shouldn't you use a GPT model to judge a GPT-based system, and what's the fix?**
Self-preference bias — models tend to rate their own family's outputs more favorably, inflating scores. Use a judge from a different family (or an ensemble of diverse judges) so the evaluation isn't skewed toward the system under test.

**Q5 (gotcha). What happens if some eval items also appear in your training data, and how do you prevent it?**
You'd be measuring memorization rather than generalization, producing falsely high scores. Prevent it by keeping the eval set strictly separate from training data, version-controlling it, and never sourcing eval items from the training set.

---

## Section 3 — Baseline Runs

### The problem: "better" is meaningless without a "before"

You cannot claim fine-tuning improved anything unless you know how models performed *beforehand*. A **baseline** is a reference measurement you compare against. Running baselines does two jobs: it sets the bar your fine-tuned model must beat, and it tests the Section 1 hypothesis that prompting alone isn't enough — sometimes a good prompt on a strong model already hits your target, and the honest finding is "we didn't need to fine-tune."

### Which models to baseline

For a project comparing approaches, run your eval on a spread:

- **A strong proprietary API model** (a top-tier hosted model) with your best prompt — represents "prompting a big model."
- **A second strong model from a different provider** — guards against a result that's just quirks of one model.
- **The small open model you plan to fine-tune, in its un-fine-tuned form** (its base or instruct version) — this is the critical one, because it's the *starting point* for fine-tuning. Its score is what your fine-tune must improve on.
- **(If the task is knowledge-heavy) a RAG configuration** — a model with retrieval, to represent the RAG approach in your eventual comparison.

### The cardinal rule: make it a fair comparison

Baselines are only meaningful if every model is measured under the *same conditions*: the same eval set, the same grader/judge, the same **temperature** (fix it, ideally to 0, so results are reproducible), and a comparable prompting effort for each. Changing any of these between models means you're measuring the setup, not the models.

> **Gotcha — don't measure accuracy alone.** For each model, record three things: the **accuracy** (your eval metric), the **cost per call** (from token counts and the model's pricing), and the **latency** (how long a response takes). A model that's slightly more accurate but 20× more expensive and 5× slower may be the wrong choice — you need all three to make the comparison in Section 5 honest.

> **Gotcha — use each model's correct prompt format.** Different model families expect different **chat templates** (the exact way conversations are formatted with special marker tokens). Feeding a model the wrong format handicaps it and produces an unfair baseline. Use each model's native format.

> **Gotcha — the small base model's job is to be beaten.** Don't be alarmed that the un-fine-tuned small model scores worst — that's expected and is precisely the gap fine-tuning aims to close. The interesting question is whether fine-tuning can lift it toward (or past) the big models on your narrow task.

### Exercise 3 (hands-on)

1. Using your Section 2 harness, run the eval on at least three models: two strong API models (with your best prompt each) and the small open model you'll fine-tune (un-fine-tuned).
2. For every model, record **accuracy, cost per call, and latency** in a table.
3. Fix temperature (to 0) and use each model's native chat template so the comparison is fair.
4. If your task is knowledge-heavy, add a RAG configuration and record its three numbers too.
5. Interpret: which model leads on accuracy? Does any big model already hit your target with prompting alone (in which case, reconsider fine-tuning)? How far below is the small base model?

### Interview questions — Section 3

**Q1 (conceptual). What is a baseline and why run several before fine-tuning?**
A baseline is a reference measurement of performance before your change. Running several (strong API models, plus the un-fine-tuned small model) sets the bar to beat, tests whether prompting alone already suffices, and provides the "before" numbers without which no improvement claim is valid.

**Q2 (conceptual). Why is the un-fine-tuned small model the most important baseline?**
Because it's the exact starting point for fine-tuning — its score is what the fine-tune must improve upon. Comparing the fine-tuned model against its own base isolates the effect of fine-tuning, and the gap to the big models frames how much fine-tuning needs to close.

**Q3 (practical). What must be held constant across baseline runs, and why?**
The eval set, the grader/judge, the temperature (fixed, ideally 0), and comparable prompting effort — plus each model's native chat template. Holding these constant ensures you're measuring the models, not differences in the test setup; varying any of them invalidates the comparison.

**Q4 (gotcha). Why record cost and latency, not just accuracy, for each baseline?**
Because the best choice is multi-dimensional: a marginally more accurate model that's far costlier and slower may be worse in practice. Capturing accuracy, cost, and latency for every model is what makes the final cost/latency/accuracy comparison meaningful.

**Q5 (gotcha). A big API model already hits your success target with a good prompt. What's the responsible conclusion?**
That fine-tuning may be unnecessary for accuracy's sake — prompting already meets the bar. The remaining reason to fine-tune would be cost/latency (a cheaper, faster small model matching that quality); if that's not needed either, the honest finding is to skip fine-tuning.

---

## Section 4 — Fine-Tuning a Small Model with Experiment Tracking

### The problem: fine-tune the small model, and don't lose track of what you did

Now you fine-tune the small open model on your task and see whether it can rival the big models. Two things matter here: doing the fine-tune efficiently, and *tracking* it so you know exactly which settings produced which result.

### The efficient fine-tune, briefly

Full fine-tuning (updating all of a model's billions of weights) needs far more GPU memory than most people have. The standard efficient approach:

- **LoRA (Low-Rank Adaptation):** freeze the model's original weights and train only small "adapter" matrices inserted into some layers — well under 1% of the parameters. Cuts memory and time drastically while keeping quality close to full fine-tuning.
- **4-bit loading (QLoRA):** store the frozen base model in a compressed 4-bit format (a quarter of the usual memory) so even an 8B model fits on a consumer GPU. LoRA on a 4-bit base is called QLoRA.
- **SFT (Supervised Fine-Tuning):** train on paired input→desired-output examples, formatted with the model's **chat template** and split into a train portion and a held-out eval portion.

### Experiment tracking: why W&B

When you run more than one training job — different ranks, learning rates, epochs — you *will* lose track of which config gave which result if you rely on memory or scattered notes. **Experiment tracking** solves this: a tool that automatically records each run's hyperparameters, metrics over time, and outputs to a dashboard you can compare across runs. **Weights & Biases (W&B)** is the common choice — think of it as a hosted logbook for training runs.

The integration with the standard training stack is nearly free:

```python
# pip install wandb ; then `wandb login` (or set WANDB_API_KEY as an env var)
import os
os.environ["WANDB_PROJECT"] = "ft-capstone"   # groups your runs

from trl import SFTConfig, SFTTrainer

trainer = SFTTrainer(
    model = model,                 # your LoRA-wrapped small model
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    eval_dataset  = eval_dataset,
    args = SFTConfig(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        num_train_epochs = 2,
        learning_rate = 2e-4,
        logging_steps = 1,          # how often metrics push to W&B
        eval_strategy = "steps",
        eval_steps = 20,
        output_dir = "outputs",
        report_to = "wandb",        # <-- turns on W&B logging
        run_name = "llama3-8b-r16-lr2e4",  # a descriptive name for this run
    ),
)
trainer.train()
```

Setting `report_to="wandb"` auto-logs training loss, eval metrics, learning rate, and system resource usage at each logging step. `WANDB_PROJECT` groups related runs; `run_name` labels each one so you can tell them apart in the dashboard. You can also log *custom* numbers — like your final eval-suite accuracy, cost, and latency — with a direct call:

```python
import wandb
wandb.log({"eval_suite_accuracy": 0.86, "cost_per_call_usd": 0.0004, "latency_s": 0.9})
wandb.finish()
```

### Reading the run

In the dashboard, watch **training loss** (should trend down) *and* **eval loss** on your held-out set. When training loss keeps falling but eval loss starts rising, the model is **overfitting** — memorizing the training examples instead of learning the general pattern — and you should use fewer epochs or an earlier checkpoint.

> **Gotcha — if you don't track, you can't reproduce.** Run three fine-tunes without tracking and you won't remember which learning rate gave the good one. Always log the hyperparameters and results; an untracked good result is nearly as useless as no result, because you can't recreate it.

> **Gotcha — log the eval metric, not just training loss.** A low training loss is not the goal; a high score on your *eval suite* is. Log your actual eval-suite result for each run so you're comparing what matters, not a proxy.

> **Gotcha — name your runs.** Unnamed runs get random labels and become indistinguishable in the dashboard. Encode the key settings in `run_name` (rank, learning rate, epochs) so a run is identifiable at a glance.

> **Gotcha — never hard-code your W&B (or any) API key.** Use `wandb login` or an environment variable; a key committed to code is a leaked credential.

### Exercise 4 (hands-on)

1. Fine-tune your small model on the training split with LoRA + 4-bit, using SFT.
2. Turn on tracking with `report_to="wandb"`, set `WANDB_PROJECT`, and give the run a descriptive `run_name` encoding your hyperparameters.
3. Enable eval during training (`eval_strategy="steps"`) and watch training vs. eval loss in the dashboard; stop or roll back if eval loss rises.
4. After training, run your full eval suite (from Section 2) on the fine-tuned model and `wandb.log` the accuracy, cost per call, and latency.
5. Run a *second* fine-tune with one changed hyperparameter (e.g., a different rank or learning rate) under a new `run_name`, and compare the two runs side by side in W&B.

### Interview questions — Section 4

**Q1 (conceptual). What is experiment tracking and why is it essential when fine-tuning?**
It's automatically recording each training run's hyperparameters, metrics over time, and results to a comparable dashboard. It's essential because once you run multiple configs you'll otherwise lose track of which settings produced which result — an untracked good result can't be reliably reproduced.

**Q2 (practical). How do you enable W&B logging in the standard training stack, and what does it capture by default?**
Install and log in to wandb, then set `report_to="wandb"` in the trainer config (optionally `WANDB_PROJECT` and `run_name`). By default it logs training and eval metrics, learning rate, and system resource usage at each logging step; you can add custom metrics with `wandb.log(...)`.

**Q3 (practical). Beyond training loss, what should you log for each run and why?**
Your actual eval-suite result (accuracy) plus cost per call and latency, because low training loss is only a proxy — the project's success is defined by the eval metric and the cost/latency trade-offs, so those are what you must compare across runs.

**Q4 (gotcha). During a run, training loss keeps dropping but eval loss starts climbing. What's happening and what do you do?**
Overfitting — the model is memorizing training examples rather than generalizing, so it worsens on held-out data. Reduce epochs, lower rank/learning rate, or roll back to the checkpoint from before eval loss rose.

**Q5 (gotcha). Why name your runs and never hard-code your tracking API key?**
Unnamed runs get random labels and become indistinguishable, so encoding key hyperparameters in `run_name` keeps them identifiable. And a hard-coded API key is a leaked credential — use `wandb login` or an environment variable instead.

---

## Section 5 — Comparing Results: Cost, Latency, and Accuracy

### The problem: a table of numbers doesn't drive a decision

You now have eval results for several configurations — big-model prompting, the small base model, the fine-tuned small model, and possibly RAG. The decision they inform is multi-dimensional: not just "which is most accurate," but "which gives the best accuracy for the cost and latency I can accept." Humans reason about that far better from a *picture* than a spreadsheet, so you visualize it.

### The three dimensions, and the frontier

Every configuration has three numbers: **accuracy** (your eval metric), **cost per call**, and **latency**. The concept that ties them together is the **Pareto frontier**: the set of configurations for which you can't improve one dimension without worsening another. A config that's both cheaper *and* more accurate than another makes that other config **dominated** (never worth choosing). The frontier is where the real choices live; everything off it is strictly worse than something on it.

For a fine-tuning capstone, the money question is usually: *does the fine-tuned small model land on the frontier* — matching the big models' accuracy at a fraction of their cost and latency? If yes, that's your headline result.

### The plots (matplotlib)

**Matplotlib** is the standard Python plotting library. Three views tell the story:

**1. A grouped bar chart of accuracy per configuration** — the at-a-glance "who's most accurate."

```python
import matplotlib.pyplot as plt

configs = ["Big model A", "Big model B", "Small base", "Small fine-tuned"]
accuracy = [0.88, 0.86, 0.52, 0.87]

plt.figure()
plt.bar(configs, accuracy)
plt.ylabel("Eval accuracy")
plt.title("Accuracy by configuration")
plt.ylim(0, 1)                 # full 0–1 axis, not truncated
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("accuracy.png", dpi=150)
```

**2. A cost-vs-accuracy scatter (the key plot)** — each config is a point; up-and-to-the-left (high accuracy, low cost) is best. This is where you *see* the Pareto frontier.

```python
cost = [0.010, 0.009, 0.0003, 0.0004]   # $ per call

plt.figure()
plt.scatter(cost, accuracy)
for c, a, name in zip(cost, accuracy, configs):
    plt.annotate(name, (c, a))
plt.xlabel("Cost per call (USD)")
plt.ylabel("Eval accuracy")
plt.title("Accuracy vs. cost — up and to the left is better")
plt.tight_layout()
plt.savefig("cost_vs_accuracy.png", dpi=150)
```

**3. A latency bar chart** — the third dimension, so a "cheap and accurate but painfully slow" option can't hide.

### Reading it honestly

> **Gotcha — never compare on accuracy alone.** The grouped bar chart is seductive but incomplete. A config can win on accuracy while being dominated once cost and latency are considered. Always bring the scatter and latency views before concluding.

> **Gotcha — don't truncate the y-axis to exaggerate differences.** Starting an accuracy axis at 0.8 instead of 0 makes a 3-point gap look enormous. Use honest axes (0–1 for accuracy); misleading charts destroy your credibility.

> **Gotcha — show the noise.** Your eval has finite size, so each accuracy number has uncertainty. If you can, add **error bars** (a small range around each point, e.g. from bootstrapping — resampling your eval items to estimate the spread). Two configs whose error bars overlap heavily are *not* meaningfully different, and presenting them as different is a mistake.

> **Gotcha — label everything.** Unlabeled axes, missing units ($ per call? per 1k calls?), and no legend make a chart worse than useless — it misleads. Every axis, unit, and series gets a label.

### Exercise 5 (hands-on)

1. Assemble your configurations' three numbers (accuracy, cost per call, latency) into a small table.
2. Make the **grouped bar chart** of accuracy with an honest 0–1 axis and labels.
3. Make the **cost-vs-accuracy scatter**, annotating each point, and visually identify which configs are on the Pareto frontier and which are dominated.
4. Make the **latency** chart.
5. If you have per-item eval results, add **error bars** to the accuracy comparison (even a rough bootstrap). Write two sentences naming the Pareto-optimal choice and whether the fine-tuned small model earned a spot on the frontier.

### Interview questions — Section 5

**Q1 (conceptual). What is the Pareto frontier, and why is it the right lens for comparing model configurations?**
It's the set of configurations where you can't improve one metric (accuracy, cost, latency) without worsening another; configs off it are "dominated" — strictly worse than something on it. It's the right lens because model choice is a multi-dimensional trade-off, and the frontier isolates the genuinely defensible options.

**Q2 (practical). Which single plot best captures the fine-tuning capstone's core question, and how do you read it?**
The accuracy-vs-cost scatter. Each configuration is a point; up-and-to-the-left (high accuracy, low cost) is best, and the Pareto frontier is the upper-left boundary. The key question — whether the fine-tuned small model matches the big models' accuracy at a fraction of the cost — is answered by where its point lands.

**Q3 (practical). Why include a latency chart when you already show accuracy and cost?**
Because latency is an independent dimension a two-axis plot can't capture — a config could look great on accuracy and cost yet be too slow for the use case. Showing latency separately prevents a "cheap and accurate but painfully slow" option from appearing better than it is.

**Q4 (gotcha). A colleague's chart starts the accuracy axis at 0.8 and shows one model towering over others. What's wrong?**
The truncated y-axis visually exaggerates small differences — a 3-point gap looks huge. Honest accuracy charts should span 0–1 (or otherwise not distort magnitudes); truncated axes mislead readers and undermine credibility.

**Q5 (gotcha). Two configurations differ by 2 accuracy points on your eval. Can you plot them as clearly different? What should you add?**
Not without checking uncertainty — on a finite eval, 2 points may be within noise. Add error bars (e.g., from bootstrapping the eval items); if the bars overlap heavily, present the two as effectively tied rather than as a real difference.

---

## Section 6 — Writing It Up

### The problem: unshared, unexplained results have no impact

The work isn't finished when the plots render — it's finished when someone can *read* what you found, trust it, and act on it. A data-backed write-up (framed here as a blog post titled something like "Fine-tuning vs. RAG vs. Prompting on \[your task]") is both the deliverable and the proof of rigor. Its job is to answer a decision with evidence.

### The structure that earns trust

1. **The question and the recommendation, up front.** State what you set out to decide and your bottom-line answer in the first paragraph. Readers want the conclusion, then the evidence — don't bury it.
2. **The task and scope.** What the narrow task was and why it was a fine-tuning candidate (facts vs. behavior). This frames everything.
3. **The methodology.** How you evaluated: the eval set's size and composition, the grader(s), and *especially* how you validated the judge (its agreement with humans). Methodology is what separates a credible result from an anecdote — without it, nobody can trust or reproduce your numbers.
4. **The results.** Your plots — accuracy, the cost-vs-accuracy scatter, latency — with a sentence interpreting each. Lead with the Pareto story.
5. **The honest conclusion.** Which approach won for this task, and the trade-offs. If fine-tuning *wasn't* worth it (e.g., prompting a big model already hit the target), say so plainly — a well-documented negative result is genuinely valuable and more credible than a forced win.
6. **Limitations.** State them: eval size and its uncertainty, that results are for *one* task (don't over-generalize), the judge's validation level, any cost/latency assumptions.
7. **Reproducibility.** Link the eval set, the code/harness, and the training config (and the tracked runs) so a reader could rerun it.

### Principles that separate a good write-up from a bad one

- **Lead with the decision, support with data.** The reader should get your recommendation and the single chart that justifies it within the first screen.
- **Be honest about negatives.** "We fine-tuned and it didn't beat prompting" is a real, useful finding. Reporting it builds far more trust than cherry-picking.
- **Don't over-claim.** One task on a 100-item eval is a data point, not a universal law. Scope your claims to what you measured.

> **Gotcha — cherry-picking destroys credibility.** Showing only the runs or metrics that flatter your preferred approach, and hiding the rest, is the fastest way to lose a reader's trust (and to mislead yourself). Report the full picture, including where your chosen approach lost.

> **Gotcha — no methodology means no credibility.** Results without a described eval, grader, and judge-validation are just assertions. A skeptical reader can't distinguish a rigorous finding from a lucky one; the methodology section is what makes the numbers mean something.

> **Gotcha — over-generalizing from one task.** "Fine-tuning beats RAG" is unsupportable from a single narrow task. Say "for *this* task, under *these* conditions." The value is in the reproducible method as much as the specific result.

> **Gotcha — unreproducible write-ups age into folklore.** If nobody can rerun your experiment, your numbers become unverifiable claims people repeat without checking. Link the data, code, and configs so the work stays checkable.

### Exercise 6 (hands-on) — the capstone deliverable

Write the blog post:

1. Open with **the question and your recommendation** in the first paragraph.
2. Describe **the task and scope**, and why it was (or wasn't) a fine-tuning candidate.
3. Write the **methodology**: eval size/composition, graders, and how you validated the judge.
4. Embed your **plots** (accuracy, cost-vs-accuracy scatter, latency) with one interpreting sentence each; lead with the Pareto story.
5. State the **honest conclusion** — including a negative result if that's what you found — plus **limitations** and **reproducibility** links (eval set, code, training config/tracked runs).
6. Re-read it as a skeptic: can they tell how you measured, see where your approach lost, and rerun it? Revise until yes.

### Interview questions — Section 6

**Q1 (conceptual). What belongs in a credible write-up of a fine-tuning experiment, and in what order?**
Lead with the question and recommendation; then the task/scope; then methodology (eval size/composition, graders, judge validation); then results with plots (Pareto story first); then an honest conclusion with trade-offs; then limitations; then reproducibility links. Conclusion first, evidence after.

**Q2 (conceptual). Why is the methodology section the one that determines credibility?**
Because results without a described eval, grader, and judge validation are just assertions a reader can't verify or distinguish from luck. The methodology is what lets someone trust the numbers and reproduce them — it's the difference between a finding and an anecdote.

**Q3 (practical). Your fine-tune didn't beat prompting a big model. How should the write-up handle that?**
Report it plainly as the finding — a well-documented negative result is valuable and more credible than a forced win. Explain the trade-offs (e.g., prompting already met the accuracy target, so fine-tuning's only remaining case would be cost/latency) and let the data stand.

**Q4 (gotcha). Why is cherry-picking results self-defeating, even setting aside honesty?**
Because it misleads *you* as much as your readers — you'll draw wrong conclusions and make bad decisions based on a distorted picture — and once a reader spots the omission, they discount everything you claim. Reporting the full picture protects both your decisions and your credibility.

**Q5 (gotcha). You found fine-tuning won on your task. Why not title the post "Fine-tuning beats RAG and prompting"?**
Because a single narrow task on a finite eval doesn't support a universal claim — it's one data point under specific conditions. Scope the claim ("for this task, under these conditions") and emphasize the reproducible method, so you're not over-generalizing beyond what you measured.

---

## Gotchas summary table

| # | Where | Gotcha | Why it bites | Fix / mindset |
|---|-------|--------|-------------|----------------|
| 1 | Scoping | "Make it better" as a goal | Can't tell success from placebo | Write a one-sentence metric + target |
| 2 | Scoping | Scope creep | Dilutes training signal; mediocre everywhere | Freeze the narrow scope; ship it first |
| 3 | Scoping | Task needs facts, not behavior | Fine-tuning can't teach knowledge | Route knowledge tasks to RAG |
| 4 | Scoping | Not checking prompting first | Fine-tune wasted if a prompt already works | Try hard prompts before committing |
| 5 | Eval | Too-small eval set | Noise mistaken for signal | 100+ items; add error bars |
| 6 | Eval | All happy-path items | Passes ~100%, teaches nothing | Include edge + adversarial cases |
| 7 | Eval | Unvalidated judge | Scores are untrusted opinions | Calibrate vs. humans (kappa); iterate rubric |
| 8 | Eval | Model judges its own family | Self-preference bias inflates scores | Use a neutral-family judge, temp 0 |
| 9 | Eval | Eval data leaks into training | Measures memorization | Keep eval strictly separate; version-control |
| 10 | Baseline | Unfair comparison | Measures setup, not models | Same eval/judge/temp; native chat template each |
| 11 | Baseline | Accuracy only | Ignores cost/latency trade-offs | Record accuracy + cost + latency per model |
| 12 | Baseline | Alarm at weak base model | It's the FT starting point | Expected; the fine-tune's job is to close the gap |
| 13 | Fine-tune | Not tracking runs | Can't reproduce the good result | Log hyperparameters + metrics (e.g., W&B) |
| 14 | Fine-tune | Logging only train loss | Optimizes a proxy, not the goal | Log the eval-suite metric per run |
| 15 | Fine-tune | Unnamed runs / hard-coded key | Indistinguishable runs; leaked credential | Descriptive `run_name`; login/env var for keys |
| 16 | Fine-tune | Overfitting | Great on train, worse on new data | Watch eval loss; fewer epochs / earlier checkpoint |
| 17 | Compare | Accuracy-only comparison | A config can win accuracy yet be dominated | Use cost-vs-accuracy scatter + latency |
| 18 | Compare | Truncated y-axis | Exaggerates tiny differences | Honest 0–1 axis; label everything |
| 19 | Compare | Ignoring uncertainty | Overreads noise as real gaps | Add error bars (bootstrap); overlap = tie |
| 20 | Write-up | Cherry-picking | Misleads readers and yourself | Report the full picture, including losses |
| 21 | Write-up | No methodology | Results become unverifiable assertions | Describe eval, graders, judge validation |
| 22 | Write-up | Over-generalizing / unreproducible | One task ≠ universal law; folklore | Scope claims; link data/code/configs |

---

## Quick reference card

**1. Scope** — pick a *narrow* task where fine-tuning can help.
- Ask **facts or behavior?** Behavior/format/style → viable; knowledge → RAG.
- Good candidate: narrow, stable, high-volume/cost-sensitive, has obtainable data, not already solved by prompting.
- Write the **success metric + target** before building. Freeze scope.

**2. Eval (100+ items, with a judge)**
- Mix: ~50% happy-path, ~30% edge, ~20% adversarial. Store `input`, `ideal_output`/`criteria`, `category`.
- Graders: **deterministic** (format/objective) + **LLM-as-judge** (fuzzy, tight binary rubric).
- **Calibrate the judge** vs. ~20 human labels (agreement / Cohen's kappa); neutral judge family; temp 0. Keep eval out of training; version-control; freeze judge+eval once comparing.

**3. Baselines** — the "before".
- Run: strong API model A, strong API model B, the **small base model** (the FT starting point), + RAG if knowledge-heavy.
- Fair comparison: same eval/judge/temperature, native chat template per model. Record **accuracy + cost + latency** for each. If a big model + prompt already hits the target, reconsider fine-tuning.

**4. Fine-tune small + track**
- LoRA (freeze base, train adapters) + 4-bit (QLoRA) + SFT with the chat template; train/eval split.
- **W&B**: `wandb login`; `WANDB_PROJECT`; `report_to="wandb"`, descriptive `run_name`; auto-logs loss/lr/system. `wandb.log({...})` for eval accuracy/cost/latency.
- Watch train vs **eval loss** (overfitting = eval loss rises). Never hard-code keys.

**5. Compare (matplotlib)**
- Three numbers per config: accuracy, cost/call, latency. **Pareto frontier** = configs not dominated on all three.
- Plots: grouped **bar** (accuracy, honest 0–1 axis), **scatter** cost-vs-accuracy (up-left best — the key plot), **latency** bar. Add **error bars** (bootstrap). Label everything; don't truncate axes.
- Headline question: is the fine-tuned small model on the frontier (big-model accuracy, small-model cost/latency)?

**6. Write it up (blog: FT vs RAG vs prompting on X)**
- Order: question + **recommendation first** → task/scope → **methodology** (eval, graders, judge validation) → results (plots, Pareto story) → honest conclusion (incl. negative results) → limitations → reproducibility links.
- Lead with the decision; be honest about losses; don't over-generalize from one task; make it reproducible.

**Reference material:** guidance on scoping fine-tuning vs. RAG vs. prompting; eval-suite and LLM-as-judge practice (judge calibration, Cohen's kappa); the Weights & Biases + Hugging Face/TRL integration docs (`report_to="wandb"`, `WANDB_PROJECT`, `wandb.log`); matplotlib for the comparison plots; and general technical-writing practice for a data-backed results post.
