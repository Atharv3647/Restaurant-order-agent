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

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
MENU = {"pizza": 5, "burger": 10, "pasta": 0, "salad": 3}  # dish -> qty in stock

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
    dish_name: str
    required_qty: int
    available_qty: str                        # written by order_confirm (string, per spec)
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
        "dish_name": "",
        "required_qty": 0,
        "available_qty": "0",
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
    return ChatOllama(model=LLM_MODEL, temperature=0, **kwargs)


def default_embeddings():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=EMBED_MODEL)


def _cosine(a, b) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


def closest_dish(embeddings, dish: str) -> Optional[str]:
    """Return the in-stock menu dish whose embedding is nearest to the requested one."""
    names = [d for d, qty in MENU.items() if qty > 0 and d != dish]
    if not names:
        return None
    # nomic-embed-text expects these task prefixes
    docs = embeddings.embed_documents([f"search_document: {n}" for n in names])
    query = embeddings.embed_query(f"search_query: {dish}")
    return max(zip(names, docs), key=lambda pair: _cosine(query, pair[1]))[0]


def menu_text() -> str:
    """The dishes currently in stock, read straight from MENU (never from the LLM)."""
    return "On the menu: " + ", ".join(d for d, qty in MENU.items() if qty > 0) + "."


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
    "extract ONE dish and its quantity. Reply ONLY with JSON: "
    '{"is_food_order": bool, "dish": string|null, "quantity": int|null}. '
    "If the message is not about ordering food, is_food_order must be false. "
    "A food order counts even if the dish may not be on the menu. "
    'Example: "two burgers please" -> {"is_food_order": true, "dish": "burger", "quantity": 2}. '
    'Example: "what is the weather?" -> {"is_food_order": false, "dish": null, "quantity": null}.'
)

REPLY_SYS = (
    "TASK:REPLY\n"
    "The restaurant told the user their order is only partially available or unavailable. "
    "Classify the user's reply. Reply ONLY with JSON: "
    '{"intent": "accept"|"new_order"|"decline"|"unrelated", "dish": string|null, "quantity": int|null}. '
    "accept = user agrees to go ahead with the partial quantity; "
    "new_order = user places a different/new order (fill dish & quantity); "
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
def build_graph(llm=None, embeddings=None):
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
        while text.strip().lower().rstrip("?.!") in MENU_REQUESTS:  # free: costs no retry
            out(config, menu_text())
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
            out(config, f"Welcome! {menu_text()} What would you like to order?")
        else:
            out(config, f"{menu_text()} What would you like to order?")
        text = read_input(config)
        return {"messages": [HumanMessage(content=text)]}

    def extract_order(state: OrderState, config: RunnableConfig):
        user_text = state["messages"][-1].content
        data = _json(json_llm.invoke([SystemMessage(content=EXTRACT_SYS),
                                      HumanMessage(content=user_text)]).content)
        if not data.get("is_food_order") or not data.get("dish"):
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
        return {
            "dish_name": _norm_dish(data["dish"]),
            "required_qty": _qty(data.get("quantity")),
            "intent": "new_order",
            "status": "PENDING",
        }

    def order_confirm(state: OrderState, config: RunnableConfig):
        dish, req = state["dish_name"], state["required_qty"]
        avail = MENU.get(dish, 0)  # dish not on menu -> 0
        if avail <= 0:
            status = "NOT_AVAILABLE"
        elif avail >= req:
            status = "CONFIRMED"
        else:
            status = "PARTIAL"
        update = {"available_qty": str(avail), "status": status}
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
        ctx = (f"dish={s['dish_name']}, requested={s['required_qty']}, "
               f"available={s['available_qty']}, status={s['status']}, "
               f"order_retries_left={s['order_retries']}. ")
        if s["status"] == "PARTIAL":
            ctx += ("Tell the user only the available quantity can be served; ask whether to "
                    "go ahead with it or place a new order.")
        else:
            ctx += "Tell the user the dish is unavailable and ask them to place a new order."
        msg = say(llm, s["status"], ctx)
        if s["status"] == "NOT_AVAILABLE" and embeddings is not None:
            try:
                suggestion = closest_dish(embeddings, s["dish_name"])
            except Exception as e:  # a suggestion is optional; never lose the order over it
                suggestion = None
                out(config, f"[warning] Menu suggestion unavailable: {e}")
            if suggestion:  # added in code so the model cannot drop or change it
                msg += f" The closest dish we have is {suggestion}."
        if s["status"] == "NOT_AVAILABLE":
            msg += " " + menu_text()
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
            update.update(required_qty=int(s["available_qty"]), status="CONFIRMED")
            return update

        if intent == "new_order" and data.get("dish"):
            update.update(dish_name=_norm_dish(data["dish"]),
                          required_qty=_qty(data.get("quantity")))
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
        msg = say(llm, "COMPLETE", f"Tell the user their order of {state['required_qty']} "
                                   f"{state['dish_name']} is complete.")
        out(config, msg)
        return {"messages": [AIMessage(content=msg)], "final_result": "COMPLETED"}

    def finish_failure(state: OrderState, config: RunnableConfig):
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
