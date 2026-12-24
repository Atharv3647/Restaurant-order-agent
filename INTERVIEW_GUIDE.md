# Interview guide

## 30-second pitch
"I worked on a restaurant ordering agent using LangGraph. A customer types an order in plain English, Llama 3.2 turns it into structured data, and the graph checks stock, then simulates cooking and serving with limited retries. It takes several dishes in one order, keeps stock in SQLite, runs locally through Ollama, uses nomic-embed-text to suggest a similar dish, and has a small web interface. It read 39 of 40 test messages correctly."

Say accurately which parts you built, changed or got AI help with.

## Walkthrough of one order ("10 pizzas")
1. `user_input` shows the menu and reads the text.
2. `extract_order` asks Llama for JSON: `{"is_food_order": true, "items": [{"dish": "pizza", "quantity": 10}]}`.
3. `order_confirm` compares with the stock in SQLite. Only 5 exist, so the status is `PARTIAL`.
4. `ask_user` offers 5. A "yes" sets the quantity to 5.
5. `cook` and `serve` succeed or fail at random.
6. `finish_success` or `finish_failure` writes the last message.

## Core design idea
The model understands language. Python code makes the decisions. Stock, retries and routing are never left to the model, so they are predictable and testable.

## Questions and answers

### LangGraph
**What are state, nodes and edges?** State (`OrderState`) is the shared data. A node is a function that reads it and returns updates. An edge decides which node runs next; a conditional edge picks using the state.

**Why LangGraph and not a simple chain?** The flow has loops and branches, such as retrying the cook step. A chain is mainly linear. A `while` loop with `if` statements would also work, but the graph makes each step and route explicit.

**What does `add_messages` do?** It adds new messages to the list instead of replacing it.

**Is the history sent to the model?** No. Messages are stored in state, but each model call gets only the instruction and the current text or context.

**What stops an infinite loop?** Retry counters, plus LangGraph's `recursion_limit` of 60 steps as a safety net.

**Is it really an agent?** It is a controlled workflow with a model inside it. The model does not choose tools or plan steps. That trades flexibility for predictability.

### Models
**What is Ollama?** A program that runs models locally and offers them through a local API.

**Why Llama 3.2?** It is small, free to run locally and enough for short extraction tasks. A small model can misread unusual phrasing.

**How do you get reliable JSON?** JSON mode (`format="json"`), examples in the prompt, temperature 0, a safe parser and a fallback quantity of 1. JSON mode gives valid syntax, not correct content.

**What is temperature 0?** It makes the model pick the most likely output, so answers are more consistent.

**Why a fallback of 1?** If the quantity is missing or unreadable, the order can continue. The downside is that it may not be what the customer meant; asking them would be better.

**What about hallucinations or prompt injection?** The menu and suggestion are added by code, and stock checks are in code. The model's other sentences can still be wrong, and a crafted message could mislead its classification.

### Embeddings
**What is an embedding?** A list of numbers representing the meaning of text. Similar meanings tend to be close together.

**How is the suggestion made?** Embed the requested dish and each in-stock dish, then pick the highest cosine similarity: the dot product divided by the product of the vector lengths.

**What are `search_query:` and `search_document:`?** Task prefixes that nomic-embed-text is trained to expect.

**Is this RAG? Is there a vector database?** No to both. It is a similarity search over a few names. A large menu would justify caching the vectors or using a vector database.

**Weakness?** There is no similarity threshold, so something is suggested even for a poor match. That is why it never replaces the order automatically.

### Retries
**What are the limits?** Order 3, cook 2, serve 2. These count down on failures, so cook gets one extra try.

**What happens when serving fails?** The dish is cooked again, using one cook retry. If none remain, the order fails.

**Chance a confirmed order completes?** About 62% with these settings (60% success per cook or serve).

**Any quirk you know of?** After an unavailable dish, an unrelated or declining reply costs a second attempt. Charging once would be a sensible fix.

### Web interface
**How does it connect to the graph?** The graph runs in a background thread. One queue carries the user's text in, another carries replies out. `/start` begins an order and `/send` passes a message.

**Why a thread?** The graph blocks while waiting for input, and the thread keeps that waiting state between requests.

**Is it production ready?** No. It has one shared order, so two tabs interfere. It has no login. I would use a web framework, per-user sessions, and LangGraph interrupts with a checkpointer.

### Testing
**How do you test something random that uses a model?** The model and the dice are passed in, so tests use a fake model and fixed results. The three scenarios check order retries running out, success after failures, and cook retries running out.

**What is not tested?** Reply classification, embedding quality and the browser page.

## Database and accuracy
**Why SQLite?** It is built into Python and needs no server. A large system would use something like PostgreSQL.

**When does stock go down?** After the order is served, in one transaction: all dishes or none.

**How is accuracy measured?** `eval.py` runs 40 messages with known answers (30 orders, 10 unrelated) through Llama 3.2. A message is correct only if all dishes and quantities match.

**What was the result?** 39 of 40, or 97.5%. It is a small test that I would not treat as real-world accuracy.

**What went wrong?** "write me a python program" was read as an order for burgers, fries and pizza.

**How would you fix it?** Show the order and ask the customer to confirm before cooking. This is not built yet.

## What would you improve?
An order confirmation step, stock reservation while cooking, a similarity threshold, per-user sessions, logging, and a larger accuracy test.

## Before the interview
Run the app with the real models. Try a normal, partial, unavailable and unrelated message, and note what actually happens. Open `restaurant_agent.py` and find each node named above.