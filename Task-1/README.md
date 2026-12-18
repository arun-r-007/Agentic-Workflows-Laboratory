# Task 1 – Agentic Workflows from Scratch

Five common ways to connect AI (LLM) calls together to solve a bigger task, built in **plain Python**.
There are no frameworks (no LangChain or CrewAI). Everything uses the Python standard library, so you can read every line and see exactly what happens.

| File | Pattern | One-line idea |
|---|---|---|
| [`w1_prompt_chaining.py`](w1_prompt_chaining.py) | Prompt Chaining | Fixed steps; each output feeds the next, with a gate check |
| [`w2_routing.py`](w2_routing.py) | Routing | Classify the input, then send it to a specialised prompt |
| [`w3_parallelization.py`](w3_parallelization.py) | Parallelization | Run calls at the same time: sectioning + voting |
| [`w4_orchestrator_workers.py`](w4_orchestrator_workers.py) | Orchestrator-Workers | The AI plans subtasks at run time, workers do them, the results are merged |
| [`w5_evaluator_optimizer.py`](w5_evaluator_optimizer.py) | Evaluator-Optimizer | Generate → evaluate → revise loop until PASS |
| [`llm.py`](llm.py) | Shared | One `call_llm()` function that talks to any provider |
| [`ui.py`](ui.py) | Shared | Neat, coloured terminal output |
| [`tools/screenshot.py`](tools/screenshot.py) | Helper | Makes the output pictures used in this README |

---

## Contents
1. [Setup](#1-setup)
2. [How to run](#2-how-to-run)
3. [The shared files: `llm.py` and `ui.py`](#3-the-shared-files)
4. [Workflow 1 – Prompt Chaining](#workflow-1--prompt-chaining)
5. [Workflow 2 – Routing](#workflow-2--routing)
6. [Workflow 3 – Parallelization](#workflow-3--parallelization)
7. [Workflow 4 – Orchestrator-Workers](#workflow-4--orchestrator-workers)
8. [Workflow 5 – Evaluator-Optimizer](#workflow-5--evaluator-optimizer)
9. [Comparing the five patterns](#comparing-the-five-patterns)
10. [Speed, limits and troubleshooting](#speed-limits-and-troubleshooting)
11. [Making the output pictures](#making-the-output-pictures)

---

## 1. Setup

1. Install **Python 3.10+** from python.org. On Windows, tick **"Add Python to PATH"** during install.
2. Get a free API key from **[openrouter.ai/keys](https://openrouter.ai/keys)**.
3. Create a file named **`.env`** in this folder:

```ini
# Which provider to use: openrouter, mock, anthropic, openai, ollama
LLM_PROVIDER=openrouter

# Your OpenRouter API key
OPENROUTER_API_KEY=sk-or-...

# Model ID from openrouter.ai/models (free ones end with ":free")
LLM_MODEL=nvidia/nemotron-3.5-lightning:free

# Hidden "thinking" before answering: off = much faster (default), on = slower but deeper
LLM_REASONING=off
```

> `.env` is listed in `.gitignore`, so your key is never committed to git.

**No key yet?** Set `LLM_PROVIDER=mock`. Every workflow then runs offline with fake replies, which is good for learning the flow.

**Other providers:** `anthropic` (needs `ANTHROPIC_API_KEY`), `openai` (needs `OPENAI_API_KEY`), or `ollama` (free and runs on your own PC; install Ollama, then run `ollama pull llama3.2`).

---

## 2. How to run

Open a terminal in this folder and run one file at a time:

```
python w1_prompt_chaining.py
python w2_routing.py
python w3_parallelization.py
python w4_orchestrator_workers.py
python w5_evaluator_optimizer.py
```

Each workflow prints:
- a **title box**, showing the pattern name and which model is used
- a **flow** line, a one-line picture of how data moves
- **coloured sections** for each step, with the time it took
- the model's replies with their Markdown formatted (bold, headings, bullet lists)
- a **✔ Done in X s** line at the end

---

## 3. The shared files

### `llm.py` – one function to talk to any AI

Every workflow calls the AI through one function:

```python
call_llm(prompt, system="You are a helpful assistant.") -> str
```

| Argument | Meaning | Example |
|---|---|---|
| `prompt` | What you ask | `"Write a 3-point outline about solar energy"` |
| `system` | The AI's role or personality | `"You are a billing specialist."` |
| returns | The AI's text reply | `"1. Lower bills ..."` |

**How it works inside:**

```
call_llm(prompt)
   │
   ├─ _load_env()        reads .env into environment variables (runs once at import)
   ├─ PROVIDER?          openrouter / anthropic / openai / ollama / mock
   ├─ build JSON payload {model, messages:[system, user]}
   ├─ _post(url, ...)    sends the HTTP request with urllib (standard library)
   │     ├─ 429/502/503 (busy)        → wait 5s, 10s, 15s and retry
   │     └─ daily limit reached       → stop at once with a clear message
   └─ return reply text
```

Key details:
- **`_load_env()`** reads `KEY=VALUE` lines from `.env`, so no `python-dotenv` package is needed. If you set a variable in the terminal, that value wins over the file.
- **`reasoning: {enabled: false}`** is sent to OpenRouter unless `LLM_REASONING=on`. Many free models silently "think" through thousands of hidden tokens first. Turning that off made each call **about 18× faster** (40s → 2.2s). If a model refuses this setting, the code repeats the request without it.
- **`LLMError`** is raised for API problems (wrong key, limit reached and so on). The workflows catch it and show a clean red message instead of a long traceback.
- **`_mock()`** returns predictable fake replies based on keywords. For example, a prompt containing "classify" and "refund" returns `billing`, so every workflow runs offline.

### `ui.py` – neat terminal output

Uses ANSI colour codes (standard library only). Main helpers:

| Function | What it prints |
|---|---|
| `banner(title, subtitle, model)` | The purple box at the top |
| `flow(text)` | The grey one-line diagram |
| `section(title, color, note)` | A coloured `▌ Step …` header with the time taken |
| `panel(text, color)` | A model reply with a coloured left bar; renders `**bold**`, `# headings`, lists, tables and `---` |
| `tag(name, msg)` / `badge(text, color)` | `[router]` status lines and coloured labels like ` PASS ` |
| `final(text)` / `done(start)` | The green FINAL RESULT block and the `✔ Done in Xs` line |
| `run(main)` | Runs a workflow and shows API errors neatly |

Set `NO_COLOR=1` to switch colours off.

---

## Workflow 1 – Prompt Chaining

**File:** [`w1_prompt_chaining.py`](w1_prompt_chaining.py)

### Idea
Like an **assembly line**: the task is split into **fixed steps**, and each step's output becomes the next step's input.
Between steps, a **gate** (a normal Python check, not AI) can stop the chain if something looks wrong.

```
"why renewable energy matters"
        │
        ▼
 [LLM] Step 1: Outline ──► GATE: is the outline non-empty? ──✖──► stop with an error
        │                        │ ✔
        ▼                        ▼
 [LLM] Step 2: Draft a 150-word article from the outline
        │
        ▼
 [LLM] Step 3: Polish grammar and clarity  ──►  FINAL RESULT
```

### How the code works

```python
STEPS = [
    ("Outline", "Write a 3-point outline for a short article about: {x}"),
    ("Draft",   "Write a 150-word article that follows this outline:\n{x}"),
    ("Polish",  "Polish this article ... Return ONLY the polished article ...:\n{x}"),
]
```

1. **`STEPS`** is a list of prompt templates. `{x}` is a placeholder.
2. **`prompt_chain(topic)`** starts with `result = topic`, then loops through the steps:
   ```python
   result = call_llm(template.format(x=result))   # previous output goes into {x}
   ```
3. After step 1, **`gate_outline_ok()`** checks that the outline isn't empty. If the check fails, the code raises an error and the chain stops. This keeps bad data from flowing into later steps.
4. The last step is shown in **green** as the final result.

> **Prompt tip:** the Polish prompt says *"Return ONLY the polished article"*. Without it, models add text like *"Here's a polished version…"* at the start.

### Output

![Workflow 1 output](docs/images/w1_prompt_chaining.svg)

### What the output shows
| Part | Meaning |
|---|---|
| **Step 1/3 · Outline (2.7s)** | The AI made a numbered outline with 3 sections. `ui.panel` turned its Markdown into bold headings and coloured bullets. |
| **[gate] PASS** | The Python check passed, so the chain continued. |
| **Step 2/3 · Draft (2.2s)** | The outline was sent back into the AI, which wrote the full article from it. |
| **Step 3/3 · Polish → FINAL RESULT (1.4s)** | The draft was sent in again; the AI returned a cleaner version (in green). |
| **✔ Done in 6.4s** | 3 AI calls, one after another. |

**Use this pattern when** a task always follows the same clear steps, for example outline → write → translate, or extract → check → format.

---

## Workflow 2 – Routing

**File:** [`w2_routing.py`](w2_routing.py)

### Idea
Like a **receptionist**: first decide **what kind** of message it is, then send it to the right **specialist**.
Each specialist has its own system prompt, so it answers in the right style.

```
customer message
      │
      ▼
 [LLM] classify → one word ──┬── "billing"   ──► [LLM as billing specialist]
                             ├── "technical" ──► [LLM as support engineer]
                             └── "general"   ──► [LLM as friendly agent]
```

### How the code works

```python
ROUTES = {
    "billing":   "You are a billing specialist. Be precise about charges and refunds.",
    "technical": "You are a technical support engineer. Give numbered troubleshooting steps.",
    "general":   "You are a friendly customer service agent.",
}
```

1. **`classify(query)`** asks the AI to answer with **one word only**, then cleans the reply (lowercase, removes `.` `*` and so on).
   ```python
   return label if label in ROUTES else "general"   # safe fallback
   ```
   If the AI says something unexpected, the code falls back to `general` instead of crashing.
2. **`route(query)`** calls the AI a **second time**, with the chosen specialist's system prompt:
   ```python
   return category, call_llm(query, system=ROUTES[category])
   ```
3. **`main()`** sends 3 test messages, one of each type. Each category gets its own colour: billing = yellow, technical = purple, general = blue.

### Output

![Workflow 2 output](docs/images/w2_routing.svg)

### What the output shows
| Message | Routed to | Notice |
|---|---|---|
| "I was charged twice … refund" | **BILLING** | It asks for an account email, the date and the amount: precise, as the billing prompt asked. |
| "The app shows an error and crashes …" | **TECHNICAL** | It gives **numbered troubleshooting steps**, exactly as the technical system prompt said. |
| "What are your opening hours?" | **GENERAL** | A short, friendly answer. |

Each message uses **2 AI calls**: 1 to classify and 1 to answer. That's 6 calls in total, done in about 7.8s.

**Use this pattern when** different kinds of input need different handling, such as support tickets, sending easy questions to a cheap model and hard ones to a strong model, or multi-language input.

---

## Workflow 3 – Parallelization

**File:** [`w3_parallelization.py`](w3_parallelization.py)

### Idea
Run **several AI calls at the same time**, then combine the results in Python. There are two kinds:

```
A) SECTIONING – split one job into independent parts
   product ──┬──► [LLM] pros              ─┐
             ├──► [LLM] cons               ├──► joined report
             └──► [LLM] target customers  ─┘      (all 3 at the same time)

B) VOTING – ask the SAME question several times, take the majority
   content ──┬──► [LLM] SAFE?  ─┐
             ├──► [LLM] SAFE?   ├──► Counter → most common answer wins
             └──► [LLM] SAFE?  ─┘
```

### How the code works

1. **`run_parallel(prompts)`** is the engine. A `ThreadPoolExecutor` sends every prompt at once:
   ```python
   with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
       return list(pool.map(call_llm, prompts))
   ```
   `pool.map` keeps the results in the **same order** as the prompts.
2. **`sectioning(product)`** builds 3 different prompts (pros, cons, target customers), runs them in parallel and returns `[(aspect, text), ...]`.
3. **`voting(content, n=3)`** sends the **same** prompt 3 times, cleans each vote, and uses `Counter(votes).most_common(1)` to pick the winner.

### Output

![Workflow 3 output](docs/images/w3_parallelization.svg)

### What the output shows
| Part | Meaning |
|---|---|
| **Pros / Cons / Target Customers** | 3 separate answers in green, red and blue, all written at the same time |
| **[time] all 3 parts finished in 1.3s** | Run one after another, 3 calls would take about 3 × the time. In parallel, it takes about as long as the slowest single call. |
| **[votes] SAFE SAFE SAFE** | The 3 independent votes |
| **[result] SAFE (3/3 votes)** | All 3 votes agreed, so the result is very confident. A 2/3 result would mean the AI wasn't sure. |
| **✔ Done in 1.9s** | 6 AI calls in under 2 seconds |

**Use this pattern when** parts of a job don't depend on each other (to save time), or when you want a more reliable "majority" answer (for safety checks, grading or classification).

---

## Workflow 4 – Orchestrator-Workers

**File:** [`w4_orchestrator_workers.py`](w4_orchestrator_workers.py)

### Idea
Like a **manager and a team**. The difference from Workflow 3 is that **the AI decides the subtasks at run time**; they aren't written in the code.

```
task: "Write a short briefing on electric cars"
   │
   ▼
 [LLM Orchestrator]  "Break this into 2-4 subtasks, reply ONLY with JSON"
   │   → [{"worker":"researcher","task":"..."}, {"worker":"writer","task":"..."}]
   ▼
 ┌──────────────┬──────────────┬──────────────┐   (in parallel)
 [researcher]    [writer]       [critic]          each has its own system prompt
 └──────┬───────┴──────┬───────┴──────┬───────┘
        ▼
 [LLM Synthesiser]  "Combine these worker results into one coherent answer"
        │
        ▼
   FINAL RESULT
```

### How the code works

1. **`WORKER_ROLES`** lists the available workers and their system prompts (researcher, writer, critic).
2. **`plan(task)`** asks the AI for a **JSON list** of subtasks. AI models often add extra text around JSON, so a regex pulls out just the `[...]` part:
   ```python
   match = re.search(r"\[.*\]", reply, re.DOTALL)
   return json.loads(match.group(0)) if match else []
   ```
3. **`run_worker(sub)`** runs one subtask with that worker's role. All workers run **in parallel** with `ThreadPoolExecutor`.
4. **`orchestrate(task)`** joins all worker results into one text and makes a **final AI call** to combine them into a single answer.

### Output

![Workflow 4 output](docs/images/w4_orchestrator_workers.svg)

> Long replies are shortened in the picture (`⋮ more lines`). The full text is in [`docs/output/w4_orchestrator_workers.txt`](docs/output/w4_orchestrator_workers.txt).

### What the output shows
| Part | Meaning |
|---|---|
| **Step 1 · Orchestrator plan (2 subtasks)** | The AI chose **researcher** and **writer**. It skipped the critic this time; the plan can change on every run. |
| **Step 2 · Workers (ran in parallel)** | Each worker's answer in its own colour |
| **[synthesiser] combined 2 results** | The final AI call merged both results |
| **FINAL RESULT** | A structured briefing on electric cars |
| **✔ Done in 17.9s** | 4 AI calls: plan, 2 workers, synthesis |

### ⚠ A real limitation this run shows
Look at the **writer**'s answer: *"I need some context regarding the research topic. Could you please specify…"*
The writer ran **at the same time** as the researcher, so it **never saw the research**. The workflow still worked, because the **synthesiser** received both results and wrote a good final briefing.
**Ways to improve it:**
- run workers that depend on others **after** them, for example researcher first, then writer
- or give each worker the original task as context, not just its subtask

**Use this pattern when** you can't know the steps in advance: complex research, code changes across several files, or reports on any topic.

---

## Workflow 5 – Evaluator-Optimizer

**File:** [`w5_evaluator_optimizer.py`](w5_evaluator_optimizer.py)

### Idea
Like a **writer and a teacher**. One AI writes an answer, a second AI checks it against **clear criteria**, and the writer fixes it using the feedback. This repeats until the answer **passes** (or the maximum number of rounds is reached).

```
task ──► [Generator] ──► answer ──► [Evaluator: meets CRITERIA?]
              ▲                              │
              │        FAIL + feedback       │
              └──────────────────────────────┤
                                             │ PASS
                                             ▼
                                       FINAL RESULT
```

### How the code works

```python
CRITERIA = "accurate, under 100 words, and includes one concrete example"
```

1. **`generate(task, previous, feedback)`**:
   - first round: just answers the task
   - later rounds: *"Improve your answer. Previous answer: … Feedback to fix: …"*
2. **`evaluate(task, answer)`** asks the AI to reply `PASS: <reason>` or `FAIL: <what to fix>`, and returns `(passed, verdict)`.
3. **`evaluator_optimizer(task, max_rounds=4)`** runs the loop:
   ```python
   for round_no in range(1, max_rounds + 1):
       answer = generate(task, answer, feedback)
       passed, feedback = evaluate(task, answer)
       if passed:
           break
   else:
       ui.warn("stopped after 4 rounds without a PASS")   # never loops forever
   ```
4. Each round shows the answer's **word count**, so you can check the "under 100 words" rule yourself.

### Output

![Workflow 5 output](docs/images/w5_evaluator_optimizer.svg)

> **Note:** this picture was made in **mock mode** (fake replies), because the free daily API limit ran out while the screenshots were being made. It still shows the loop correctly: round 1 **FAIL**, round 2 **PASS**. To replace it with real output, run `python tools/screenshot.py w5_evaluator_optimizer`.

**Real run (with `nvidia/nemotron-3.5-lightning:free`):**

| Round | Answer | Evaluator |
|---|---|---|
| 1 | A long answer with headings, examples (Google Maps, Stripe, GitHub APIs) and a "Why APIs matter" section, about **500 words** | **FAIL**: *"The answer exceeds 100 words (it's approximately 500+ words). Please condense the explanation to within 100 words while retaining accuracy and a concrete example."* |
| 2 | *"An API (Application Programming Interface) is a defined set of rules that lets one software system communicate with another … A concrete example is the Twitter API, which allows apps to post tweets or fetch timelines …"* (about 100 words) | **PASS**: *"The answer accurately defines an API, stays under 100 words, and includes a concrete example using the Twitter API."* |

### What the output shows
- **The loop works:** the first answer broke the 100-word rule, the evaluator explained exactly what to fix, and the second answer fixed it.
- **`max_rounds`** is a safety limit, so a strict evaluator can never cause an endless loop (and an endless bill).

**Use this pattern when** there are clear quality rules and revising the answer improves it: word limits, writing style, code that must pass tests, or translations that must keep meaning.

---

## Comparing the five patterns

| Pattern | Who decides the steps? | Calls in parallel? | AI calls per run* | Best for |
|---|---|---|---|---|
| 1. Prompt Chaining | Code (fixed) | No | 3 | Fixed multi-step tasks |
| 2. Routing | AI picks **one** path | No | 2 per message | Different kinds of input |
| 3. Parallelization | Code (fixed) | **Yes** | 3 + 3 | Speed, or majority votes |
| 4. Orchestrator-Workers | **AI plans** at run time | **Yes** | 1 + N + 1 | Open-ended, complex tasks |
| 5. Evaluator-Optimizer | Loop until good | No | 2 per round | Meeting quality criteria |

\* Approximate, as used in these demos.

**Simple rule:** start with the simplest pattern that works (1 or 2). Move to 4 or 5 only when the task really needs the AI to plan or to check its own work.

---

## Speed, limits and troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Each reply takes 30–60s | The model is "thinking" (hidden reasoning tokens) | Keep `LLM_REASONING=off` in `.env` (the default) |
| `requires a non-empty 'tools' array` | The model only does tool calling, not chat (e.g. `scaledown/toolcall-*`) | Pick a chat model, e.g. `nvidia/nemotron-3.5-lightning:free` |
| `model busy (HTTP 429), retrying…` | Too many people are using that free model right now | The code retries automatically; or switch `LLM_MODEL` |
| `OpenRouter free daily limit reached` | Free accounts get **50 requests/day** (all five workflows ≈ 25) | Wait until 00:00 UTC (5:30 AM India time), use `LLM_PROVIDER=mock`, or add $10 credit on OpenRouter for 1000/day |
| Strange symbols like `[36m` | Your terminal doesn't support colours | Set `NO_COLOR=1` |

Free models that worked in testing: `nvidia/nemotron-3.5-lightning:free` (fastest), `nvidia/nemotron-3.5-super-vl:free`, `google/gemma-4-26b-a4b-it:free`, `z-ai/glm-5.3:free`.

---

## Making the output pictures

The pictures in this README are made by [`tools/screenshot.py`](tools/screenshot.py) (standard library only). It runs a workflow, captures its coloured output, and draws it as an SVG terminal window.

```
python tools/screenshot.py all                      # run all five (≈ 25 API requests) and redraw the pictures
python tools/screenshot.py w5_evaluator_optimizer   # just one workflow
python tools/screenshot.py all --render-only        # redraw from the saved output, no API calls
```

- The pictures are saved in `docs/images/`, and the full text output in `docs/output/`.
- If a run fails (for example, the daily limit is reached), the old picture is **kept**, not overwritten.
- Long replies are shortened in the picture, but every step header is kept.

---

## Project structure

```
Task-1/
├── .env                          your settings + API key (not committed)
├── .gitignore
├── README.md                     this file
├── llm.py                        call_llm(): talks to OpenRouter / Anthropic / OpenAI / Ollama / mock
├── ui.py                         coloured terminal output
├── w1_prompt_chaining.py
├── w2_routing.py
├── w3_parallelization.py
├── w4_orchestrator_workers.py
├── w5_evaluator_optimizer.py
├── tools/
│   └── screenshot.py             makes the README pictures
└── docs/
    ├── images/                   output pictures (SVG)
    └── output/                   full text output of each run
```
