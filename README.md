# 🍕 Restaurant Order Management Agent (LangGraph)

A small AI agent that takes a food order, checks the menu, cooks it, and serves it.
It is built with [LangGraph](https://langchain-ai.github.io/langgraph/) and uses Llama 3.2, running locally through [Ollama](https://ollama.com), to understand what the customer types. When a dish is unavailable, `nomic-embed-text` embeddings pick the closest in-stock dish to suggest.

It is **not** a general chatbot. If you ask it something unrelated to food ordering, it politely says so.

---

## What it does (in plain words)

1. The agent shows the dishes in stock, and you type an order, e.g. `3 burgers`. Type `menu` at any time it asks for input to see the list again (this costs no attempt).
2. The LLM pulls out the **dish** and the **quantity**.
3. The `order_confirm` node checks the menu and decides one of three things:
   - ✅ **CONFIRMED**: enough stock, go cook it.
   - 🟡 **PARTIAL**: some stock, but less than you asked for. You choose: accept the smaller amount, or order something else.
   - ❌ **NOT_AVAILABLE**: dish not on the menu or stock is 0. You order again.
4. The `cook` node cooks it (60% success, 40% fail).
5. The `serve` node serves it (60% success, 40% fail).
6. If everything works, you get "your order is complete". If retries run out anywhere, the agent apologises and stops.

---

## The flow

START
  │
  ▼
user_input ──► extract_order ──(not food)──► user_input   (costs 1 order retry)
                  │
                  ▼ (food order)
            order_confirm ──CONFIRMED──────────────► cook
                  │
        PARTIAL / NOT_AVAILABLE
                  ▼
              ask_user ──accept partial──► cook
                  │
                  └─new order──► order_confirm   (loop, max 3 attempts)

cook ──success (READY)──► serve ──success──► finish_success ──► END
  │                         │
  └─fail: retry cook        └─fail: prepare_recook ──► cook
     (out of retries)          (out of retries)
          ▼                          ▼
      finish_failure ──► END     finish_failure ──► END
---

## Retry rules

| Counter | Starts at | Meaning |
|---|---|---|
| `order_retries` | 3 | Attempts to get an order the customer is happy with |
| `cook_retries` | 2 | Cook gets 1 extra try after a failure |
| `serve_retries` | 2 | Serving can fail at most 2 times |

Details:
- **Order retries** go down by 1 each time an attempt does not end in an accepted order. That includes an unrelated message, an unavailable dish, or a rejected partial order.
- **Cook failure**: counter goes down by 1. When it reaches 0 the agent apologises and ends.
- **Serve failure**: `serve_retries` goes down by 1 and the order is sent back to cook. This re-cook uses up 1 cook retry.
- If cook has no retries left when serving fails, the agent will **not** cook again. It apologises and ends.
- When any counter hits 0, the agent knows that path is over.

---

Tech stack Technology What it does here Why it is used Python 3.10+ All backend code Strong support for AI libraries LangGraph Runs the order as a graph of steps with shared state Handles branches and retry loops clearly LangChain Core Message types for the model Common interface, so models can be swapped langchain-ollama Connects Python to Ollama Gives ready-made chat and embedding classes Ollama Runs the models locally Free after download, no API key, data stays local Llama 3.2 Reads the order, classifies replies, writes messages Small enough to run on an ordinary computer nomic-embed-text Turns dish names into vectors Finds the most similar dish Python http.server Serves the web page and two endpoints No web framework to install HTML, CSS, JavaScript Menu, chat and prompt box No build step needed

How it works, from input to output:-- read this foe the interview

1. Browser (HTML, CSS, JavaScript)

index.html shows the menu, chat and prompt box. When you press Enter, JavaScript sends your text as JSON to /send using fetch, and disables the Send button while it waits.

2. Web server (Python http.server and threads)

app.py receives the request and puts the text into the inbox queue. The graph, waiting in a background thread, takes it and continues. In the terminal version, input() replaces steps 1 and 2.

3. Workflow (LangGraph)

build_graph() connects the nodes and compiles them. Each node reads the shared OrderState, returns only the fields it changes, and LangGraph merges them. A router function then picks the next node.

4. Understanding the order (LangChain, Ollama, Llama 3.2) extract_order builds a SystemMessage (instructions and examples) and a HumanMessage (your text). ChatOllama, from langchain-ollama, sends them to Ollama on your computer. Ollama runs Llama 3.2, which splits the text into tokens and generates the answer one token at a time. JSON mode keeps the output valid JSON. For "two burgers", the expected answer is {"is_food_order": true, "items": [{"dish": "burger", "quantity": 2}]}. Python parses it with _json(), then tidies it with _norm_dish() and _qty().

5. Checking stock (plain Python)

order_confirm looks up every dish in the SQLite database and sets CONFIRMED, PARTIAL or NOT_AVAILABLE. No model is involved.

6. Partial or unavailable orders

ask_user has Llama 3.2 write a short explanation, waits for your reply, then has Llama classify it as accept, new_order, decline or unrelated.

7. Suggesting a dish (nomic-embed-text)

Only for unavailable dishes:

OllamaEmbeddings sends the in-stock dish names and the requested name to nomic-embed-text. The model returns a vector (a list of numbers) for each. _cosine() scores how closely each menu vector points the same way as the requested one. The highest score is added to the reply as a suggestion.
 8. Cooking and serving (LangGraph and Python)

cook and serve use random numbers, with a 60% chance of success. Routers retry or stop according to the counters in the state.

9. Output

finish_success or finish_failure has Llama 3.2 write the closing message and sets final_result. The order is saved, and stock goes down only if it completed. Each message goes into the outbox queue. app.py collects them until the graph needs input or finishes, then returns JSON containing replies, done and menu. JavaScript displays them in the chat. Messages arrive together, not word by word.

(Cook and serve are random, so your run will differ.)

---

## Performance monitoring (LLM proxy)

The agent's model calls now go through a monitoring proxy, part of a separate project, the Local LLM Performance & Observability Dashboard.

### Code change
In `restaurant_agent.py`, `default_llm()` and `default_embeddings()` now set `base_url`:

```python
ChatOllama(model=LLM_MODEL, temperature=0,
           base_url="http://127.0.0.1:8001", **kwargs)

OllamaEmbeddings(model=EMBED_MODEL,
                 base_url="http://127.0.0.1:8001")
```

The agent's graph, prompts, retry rules and database logic are unchanged.

### Effect on the architecture

Before:

Agent ──► Ollama (port 11434)


After:

Browser ──► app.py (8000) ──► LangGraph agent │ ▼ Proxy (8001) ──► Ollama (11434) │ ▼ SQLite metrics.db ──► Dashboard (8502) ▲ CPU / RAM / GPU monitor


- **New request path:** the proxy forwards requests to Ollama and passes the replies back.
- **What is measured:** chat calls are recorded with TTFT, latency, token counts, speed and errors. Embedding calls are forwarded but not recorded.
- **Separate data:** metrics are stored in the dashboard's `metrics.db`, apart from the restaurant database.
- **New dependency:** the proxy must be running, or model calls fail. This also applies to `eval.py`. `run_tests.py` uses a fake model, so it is unaffected.

### Run order
1. Start Ollama.
2. In the dashboard folder: `uvicorn proxy:app --port 8001`
3. In the dashboard folder: `streamlit run dashboard.py --server.port 8502`
4. In this folder: `python app.py`

---

Agent: Welcome! What would you like to order?
You: 10 pizzas
Agent: We only have 5 pizzas. Go ahead with 5, or order something else?
You: yes go ahead
[kitchen] Cooking failed.
[kitchen] Cooking done.
[waiter] Served.
Agent: Your order is complete. Enjoy!
FINAL RESULT: COMPLETED
```

(Cook and serve are random, so your run will differ.)

---

## Test cases

| Test | Scenario | Expected |
|---|---|---|
| **TC1** | Unrelated question, then a partial order, rejected, then an unavailable dish | END because order retries ran out |
| **TC2** | Available order. Cook fails once, then succeeds. Serve fails once, re-cook succeeds, serve succeeds | COMPLETED |
| **TC3** | Partial order rejected, then a full order. Cook fails once, then succeeds. Serve fails, re-cook succeeds, serve fails again | NOT_COMPLETED because cook retries are used up |

`run_tests.py` replaces the LLM with a simple rule-based fake and replaces the random dice with a fixed list of outcomes, so the results are the same every run.

---

## Project files

```
restaurant-order-agent/
├── restaurant_agent.py   # the LangGraph agent (state, nodes, edges)
├── run_tests.py          # simulates TC1, TC2, TC3
├── requirements.txt      # dependencies
├── .gitignore
└── README.md
```

---

## Settings you can change

At the top of `restaurant_agent.py`:

- `MENU`: dishes and stock
- `COOK_SUCCESS_PROB`: default `0.6`
- `SERVE_SUCCESS_PROB`: default `0.6`
- `ORDER_RETRIES`, `COOK_RETRIES`, `SERVE_RETRIES`: default `3`, `2`, `2`
- `LLM_MODEL` (default `llama3.2`) and `EMBED_MODEL` (default `nomic-embed-text`)

---

## Assumptions

- If you give a dish but no quantity, the quantity defaults to 1.
- An unrelated message uses up one of the 3 order attempts.
- Serve success probability was not specified, so 60% is assumed.

## Limitations

-One dish per order.
-Cooking and serving are random simulations
-The web app handles one order at a time, for one user


## Customer chat, recommendations and cancellation updates

- Customer chat uses a single HTTP request per message (it does not run the legacy interactive LangGraph input loop).
- Unrelated messages and rejected stock requests consume one of three attempts per customer/table session. Switching tables starts a fresh attempt counter.
- Menu/recommendation requests are answered from the live available SQLite menu and do not call the LLM or consume an attempt.
- LLM extraction has a 4.5-second request timeout. This is a timeout guard, not a guarantee that every local-model response completes within five seconds.
- Customers can view active orders and cancel an order while its status is `confirmed`. Cancellation releases stock reservations in one SQLite transaction and is idempotency-protected; orders already `preparing`, `ready`, or `served` cannot be cancelled through the customer endpoint.
- After cancellation, the customer can submit a replacement order.