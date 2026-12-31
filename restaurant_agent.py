"""
Restaurant order management agent built with LangGraph.

Flow:
  user_input -> extract_order -> order_confirm -> (cook | ask_user | END)
  ask_user   -> (cook | order_confirm | user_input | END)
  cook       -> (serve | cook | END)
  serve      -> (END complete | prepare_recook -> cook | END failure)
"""
import json
import math
import random
import re
from typing import Annotated, Callable, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

import db

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
# The menu and stock live in SQLite (see db.py)
COOK_SUCCESS_PROB = 0.6   # 40% chance of failure
SERVE_SUCCESS_PROB = 0.6  # not specified in the brief, assumed same as cook

ORDER_RETRIES = 3
COOK_RETRIES = 2
SERVE_RETRIES = 2

LLM_MODEL = "llama3.2"                # language model (served locally by Ollama)
EMBED_MODEL = "nomic-embed-text"      # embedding model (served locally by Ollama)


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
class OrderState(TypedDict):
    messages: Annotated[list, add_messages]   # user + llm conversation
    items: list                               # [{"dish": str, "qty": int}]
    available_qty: str                        # written by order_confirm
    status: str   # PENDING | CONFIRMED | PARTIAL | NOT_AVAILABLE | READY | COOK_FAILED
                  # | SERVE_FAILED | COMPLETE | FAILED
    order_retries: int
    cook_retries: int
    serve_retries: int
    final_result: str                         # "" | COMPLETED | NOT_COMPLETED
    # --- internal routing helpers ---
    intent: str                               # last parsed intent from the user
    failure_reason: str


def initial_state() -> OrderState:
    return {
        "messages": [],
        "items": [],
        "available_qty": "",
        "status": "PENDING",
        "order_retries": ORDER_RETRIES,
        "cook_retries": COOK_RETRIES,
        "serve_retries": SERVE_RETRIES,
        "final_result": "",
        "intent": "",
        "failure_reason": "",
    }


# --------------------------------------------------------------------------
# LLM helpers
# --------------------------------------------------------------------------
def default_llm(**kwargs):
    from langchain_ollama import ChatOllama
    kwargs.setdefault("request_timeout", 4.5)
    return ChatOllama(model=LLM_MODEL, temperature=0,
                      base_url="http://127.0.0.1:8001", **kwargs)


def default_embeddings():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=EMBED_MODEL,
                            base_url="http://127.0.0.1:8001")


def _cosine(a, b) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def closest_dish(embeddings, dish: str, menu: dict) -> Optional[str]:
    """Return the in-stock menu dish whose embedding is nearest to the requested one."""
    names = [d for d, qty in menu.items() if qty > 0 and d != dish]
    if not names:
        return None
    # nomic-embed-text expects these task prefixes
    docs = embeddings.embed_documents([f"search_document: {n}" for n in names])
    query = embeddings.embed_query(f"search_query: {dish}")
    return max(zip(names, docs), key=lambda pair: _cosine(query, pair[1]))[0]


def menu_text(menu: dict) -> str:
    """The dishes currently in stock, read from the database (never from the LLM)."""
    names = [d for d, qty in menu.items() if qty > 0]
    return "On the menu: " + ", ".join(names) + "." if names else "Everything is sold out."


def describe(items: list) -> str:
    return ", ".join(f"{i['qty']} {i['dish']}" for i in items)


def to_items(raw) -> list:
    """Clean the model's item list and add together repeated dishes."""
    totals = {}
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and item.get("dish"):
            dish = _norm_dish(item["dish"])
            totals[dish] = totals.get(dish, 0) + _qty(item.get("quantity"))
    return [{"dish": d, "qty": q} for d, q in totals.items()]


def parse_order(json_llm, text: str) -> list:
    """Return the dishes in the message, or [] if it is not a food order."""
    data = _json(json_llm.invoke([SystemMessage(content=EXTRACT_SYS),
                                  HumanMessage(content=text)]).content)
    if str(data.get("is_food_order")).lower() != "true":
        return []
    return to_items(data.get("items"))


MENU_REQUESTS = {"menu", "show menu", "show me the menu", "what is on the menu",
                 "what's on the menu", "what do you have"}


def _qty(value) -> int:
    """Small local models can return odd quantities (null, "two", 0); fall back to 1."""
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def _json(text: str) -> dict:
    text = re.sub(r"```(?:json)?", "", text).strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def _norm_dish(d: Optional[str]) -> str:
    d = str(d or "").strip().lower()
    if d.endswith("ies"):
        return d[:-3] + "y"
    if d.endswith("s") and not d.endswith("ss"):
        return d[:-1]
    return d


EXTRACT_SYS = (
    "TASK:EXTRACT\n"
    "You are the order-taking assistant of a restaurant. From the user's message "
    "extract EVERY dish and its quantity. Reply ONLY with JSON: "
    '{"is_food_order": bool, "items": [{"dish": string, "quantity": int}]}. '
    "If the message is not about ordering food, is_food_order must be false and items empty. "
    "A food order counts even if a dish may not be on the menu. "
    'Example: "two burgers and one pizza" -> {"is_food_order": true, "items": '
    '[{"dish": "burger", "quantity": 2}, {"dish": "pizza", "quantity": 1}]}. '
    'Example: "what is the weather?" -> {"is_food_order": false, "items": []}.'
)

REPLY_SYS = (
    "TASK:REPLY\n"
    "The restaurant told the user their order is only partially available or unavailable. "
    "Classify the user's reply. Reply ONLY with JSON: "
    '{"intent": "accept"|"new_order"|"decline"|"unrelated", "items": [{"dish": string, "quantity": int}]}. '
    "accept = user agrees to go ahead with the partial quantity; "
    "new_order = user places a different/new order (list every dish in items); "
    "decline = user refuses without a new order; unrelated = not about food ordering."
)


def say(llm, task: str, context: str) -> str:
    """Have the LLM write a short user-facing message."""
    sys = SystemMessage(
        content=f"TASK:{task}\nYou are a friendly AI agent for restaurant food ordering "
        "(not a general-purpose assistant). Write 1-2 short sentences. "
        "Reply with only the message to the customer. Do not invent dishes, numbers or prices."
    )
    return llm.invoke([sys, HumanMessage(content=context)]).content


# --------------------------------------------------------------------------
# Graph builder
# --------------------------------------------------------------------------
def build_graph(llm=None, embeddings=None, db_path=None):
    db.init(db_path)
    if llm is None:
        llm = default_llm()
        json_llm = default_llm(format="json")  # forces valid JSON from Llama
        embeddings = embeddings or default_embeddings()
    else:
        json_llm = llm

    def cfg_get(config: RunnableConfig, key, default):
        return (config.get("configurable") or {}).get(key, default)

    def read_input(config: RunnableConfig) -> str:
        fn: Callable[[str], str] = cfg_get(config, "get_input", lambda p: input("\nYou: "))
        text = fn("")
        if text.strip().lower().rstrip("?.!") in MENU_REQUESTS:  # one menu response; no unbounded input loop
            out(config, menu_text(db.get_menu(db_path)))
            text = fn("")
        return text

    def roll(config: RunnableConfig, kind: str, p: float) -> bool:
        fn = cfg_get(config, "roll", None)
        return fn(kind, p) if fn else random.random() < p

    def out(config: RunnableConfig, text: str):
        cfg_get(config, "emit", lambda t: print(f"\nAgent: {t}"))(text)

    # ---- nodes ---------------------------------------------------------
    def user_input(state: OrderState, config: RunnableConfig):
        if not state["messages"]:
            out(config, f"Welcome! {menu_text(db.get_menu(db_path))} What would you like to order?")
        else:
            out(config, f"{menu_text(db.get_menu(db_path))} What would you like to order?")
        text = read_input(config)
        return {"messages": [HumanMessage(content=text)]}

    def extract_order(state: OrderState, config: RunnableConfig):
        user_text = state["messages"][-1].content
        items = parse_order(json_llm, user_text)
        if not items:
            retries = state["order_retries"] - 1
            msg = say(llm, "NOT_FOOD",
                      "The user's message is unrelated to food ordering. Politely say you are "
                      f"an AI agent for food ordering, not a general-purpose assistant. Message: {user_text}")
            out(config, msg)
            update = {"messages": [AIMessage(content=msg)], "intent": "unrelated",
                      "order_retries": retries}
            if retries <= 0:
                update["failure_reason"] = "order_retries_exhausted"
            return update
        return {"items": items, "intent": "new_order", "status": "PENDING"}

    def order_confirm(state: OrderState, config: RunnableConfig):
        menu = db.get_menu(db_path)
        items = state["items"]
        have = [menu.get(i["dish"], 0) for i in items]
        if all(n <= 0 for n in have):
            status = "NOT_AVAILABLE"
        elif all(n >= i["qty"] for i, n in zip(items, have)):
            status = "CONFIRMED"
        else:
            status = "PARTIAL"
        update = {"status": status, "available_qty": ", ".join(
            f"{i['dish']}:{n}" for i, n in zip(items, have))}
        if status == "NOT_AVAILABLE":  # a failed attempt costs one order retry
            update["order_retries"] = state["order_retries"] - 1
            if update["order_retries"] <= 0:
                update["failure_reason"] = "order_retries_exhausted"
        return update

    def ask_user(state: OrderState, config: RunnableConfig):
        """LLM explains PARTIAL / NOT_AVAILABLE (reading state), user decides."""
        s = state
        if s["failure_reason"] == "order_retries_exhausted":
            return {}
        menu = db.get_menu(db_path)
        # what we can actually serve, worked out in code
        can = [{"dish": i["dish"], "qty": min(i["qty"], menu.get(i["dish"], 0))}
               for i in s["items"] if menu.get(i["dish"], 0) > 0]
        ctx = (f"requested={describe(s['items'])}; can_serve={describe(can) or 'nothing'}. ")
        if s["status"] == "PARTIAL":
            ctx += "Ask whether to go ahead with what can be served or place a new order."
        else:
            ctx += "Say it is unavailable and ask for a new order."
        msg = say(llm, s["status"], ctx)
        if s["status"] == "PARTIAL":
            msg += f" We can serve: {describe(can)}."
        for item in s["items"]:  # suggest a swap for each dish we do not have at all
            if menu.get(item["dish"], 0) > 0 or embeddings is None:
                continue
            try:
                suggestion = closest_dish(embeddings, item["dish"], menu)
            except Exception as e:  # optional; never lose the order over it
                suggestion = None
                out(config, f"[warning] Menu suggestion unavailable: {e}")
            if suggestion:
                msg += f" Instead of {item['dish']}, the closest dish we have is {suggestion}."
        if s["status"] == "NOT_AVAILABLE":
            msg += " " + menu_text(menu)
        out(config, msg)
        reply = read_input(config)
        data = _json(json_llm.invoke([SystemMessage(content=REPLY_SYS),
                                      HumanMessage(content=reply)]).content)
        intent = data.get("intent", "unrelated")
        if intent == "accept" and s["status"] != "PARTIAL":
            intent = "decline"
        update = {"messages": [AIMessage(content=msg), HumanMessage(content=reply)],
                  "intent": intent}

        if intent == "accept":
            update.update(items=can, status="CONFIRMED")
            return update

        new_items = to_items(data.get("items"))
        if intent == "new_order" and new_items:
            update["items"] = new_items
            # PARTIAL rejected -> costs a retry. NOT_AVAILABLE was already charged in order_confirm.
            if s["status"] == "PARTIAL":
                update["order_retries"] = s["order_retries"] - 1
        else:
            update["intent"] = "other"
            if intent == "unrelated":
                out(config, "I'm an AI agent for food ordering only, so I can't help with that.")
            update["order_retries"] = s["order_retries"] - 1
        left = update.get("order_retries", s["order_retries"])
        if left <= 0 and update["intent"] != "accept":
            update["failure_reason"] = "order_retries_exhausted"
        return update

    def cook(state: OrderState, config: RunnableConfig):
        if roll(config, "cook", COOK_SUCCESS_PROB):
            out(config, "[kitchen] Cooking done.")
            return {"status": "READY"}
        out(config, "[kitchen] Cooking failed.")
        left = max(0, state["cook_retries"] - 1)
        return {"status": "COOK_FAILED", "cook_retries": left,
                "failure_reason": "cook_retries_exhausted" if left == 0 else ""}

    def prepare_recook(state: OrderState, config: RunnableConfig):
        # A serve failure sends the order back to the kitchen; this consumes one cook retry.
        out(config, "[kitchen] Re-cooking after serve failure.")
        return {"cook_retries": state["cook_retries"] - 1}

    def serve(state: OrderState, config: RunnableConfig):
        if roll(config, "serve", SERVE_SUCCESS_PROB):
            out(config, "[waiter] Served.")
            return {"status": "COMPLETE", "final_result": "COMPLETED"}
        out(config, "[waiter] Serving failed.")
        s_left = state["serve_retries"] - 1
        reason = ""
        if state["cook_retries"] <= 0:
            reason = "cook_retries_exhausted"
        elif s_left <= 0:
            reason = "serve_retries_exhausted"
        return {"status": "SERVE_FAILED", "serve_retries": s_left, "failure_reason": reason}

    def finish_success(state: OrderState, config: RunnableConfig):
        if not db.save_order(state["items"], True, db_path):
            msg = "Sorry, the stock changed and we can no longer complete this order."
            out(config, msg)
            return {"messages": [AIMessage(content=msg)], "status": "FAILED",
                    "final_result": "NOT_COMPLETED", "failure_reason": "out_of_stock"}
        msg = say(llm, "COMPLETE", f"Tell the user their order of {describe(state['items'])} is complete.")
        out(config, msg)
        return {"messages": [AIMessage(content=msg)], "final_result": "COMPLETED"}

    def finish_failure(state: OrderState, config: RunnableConfig):
        db.save_order(state["items"], False, db_path)
        msg = say(llm, "APOLOGY", f"Apologize: the order could not be completed. "
                                  f"Reason: {state['failure_reason']}.")
        out(config, msg)
        return {"messages": [AIMessage(content=msg)], "status": "FAILED",
                "final_result": "NOT_COMPLETED"}

    # ---- routers -------------------------------------------------------
    def after_extract(s: OrderState):
        if s["intent"] == "unrelated":
            return "finish_failure" if s["order_retries"] <= 0 else "user_input"
        return "order_confirm"

    def after_confirm(s: OrderState):
        if s["status"] == "CONFIRMED":
            return "cook"
        return "finish_failure" if s["order_retries"] <= 0 else "ask_user"

    def after_ask(s: OrderState):
        if s["intent"] == "accept":
            return "cook"
        if s["order_retries"] <= 0:
            return "finish_failure"
        return "order_confirm" if s["intent"] == "new_order" else "user_input"

    def after_cook(s: OrderState):
        if s["status"] == "READY":
            return "serve"
        return "finish_failure" if s["cook_retries"] <= 0 else "cook"

    def after_serve(s: OrderState):
        if s["status"] == "COMPLETE":
            return "finish_success"
        return "finish_failure" if s["failure_reason"] else "prepare_recook"

    # ---- wiring --------------------------------------------------------
    g = StateGraph(OrderState)
    for name, fn in [("user_input", user_input), ("extract_order", extract_order),
                     ("order_confirm", order_confirm), ("ask_user", ask_user),
                     ("cook", cook), ("prepare_recook", prepare_recook), ("serve", serve),
                     ("finish_success", finish_success), ("finish_failure", finish_failure)]:
        g.add_node(name, fn)
    g.add_edge(START, "user_input")
    g.add_edge("user_input", "extract_order")
    g.add_conditional_edges("extract_order", after_extract,
                            ["user_input", "order_confirm", "finish_failure"])
    g.add_conditional_edges("order_confirm", after_confirm, ["cook", "ask_user", "finish_failure"])
    g.add_conditional_edges("ask_user", after_ask,
                            ["cook", "order_confirm", "user_input", "finish_failure"])
    g.add_conditional_edges("cook", after_cook, ["serve", "cook", "finish_failure"])
    g.add_conditional_edges("serve", after_serve, ["finish_success", "prepare_recook", "finish_failure"])
    g.add_edge("prepare_recook", "cook")
    g.add_edge("finish_success", END)
    g.add_edge("finish_failure", END)
    return g.compile()


if __name__ == "__main__":
    app = build_graph()
    final = app.invoke(initial_state(), {"recursion_limit": 60})
    print("\nFINAL RESULT:", final["final_result"], "| reason:", final["failure_reason"] or "-")

def is_recommendation_request(text: str) -> bool:
    value = text.lower()
    triggers = ("recommend", "suggest", "what should i eat", "what can i eat", "what do you recommend", "show menu", "what is on the menu", "what's on the menu", "menu please")
    return any(term in value for term in triggers)


def recommendation_message(menu_items: list) -> str:
    available = [m for m in menu_items if m.get("is_available") and int(m.get("stock_quantity", 0)) > 0]
    if not available:
        return "Sorry, everything on our menu is currently unavailable. Please check again shortly."
    picks = available[:3]
    names = ", ".join(f"{m['name']} (₹{float(m.get('price', 0)):.2f})" for m in picks)
    return f"Here are a few dishes currently available: {names}. Which would you like to order?"
