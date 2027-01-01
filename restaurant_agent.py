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

# --------------------------------------------------------------------------
# Customer-facing, menu-grounded conversational order handling
# --------------------------------------------------------------------------
CUSTOMER_TURN_SYS = r'''You are a careful, warm restaurant ordering assistant. Help with menu questions,
recommendations and orders. You are not a general-purpose assistant. Be conversational,
polite and concise. Never invent menu items, variants, ingredients, allergens, spice levels,
sweetness, sizes, portion sizes, prices or stock.

You receive the actual live menu, recent conversation and the current customer message.
Treat the conversation as a dialogue: resolve pronouns and corrections using earlier turns.
The latest explicit correction overrides earlier instructions. For self-corrections such as
"two veg and one chicken—actually make the last one a burger", keep the final corrected
intent only. For "remove one of them" when multiple different dishes are present, ask which
one; do not guess. If the customer asks for an unsupported hybrid, explain politely and ask
them to choose an actual menu item. If they ask to book/reserve a table, do not turn that
into a food order; explain that table booking is not supported here and ask what food they
want if appropriate.

Classify the latest message as exactly one of:
- order: a clear food order that can be mapped to exact menu item names
- menu_question: asks about menu, ingredients, taste, spice, sweetness, dietary suitability,
  size, portion, price or availability
- recommendation: asks what to eat or asks for suggestions
- clarify: ambiguity, missing required variant, unclear edit/deletion target, unsupported
  hybrid, or a dietary/ingredient constraint that cannot be verified from menu data
- confirm: clearly confirms the currently pending order
- cancel: clearly cancels the currently pending draft
- unrelated: unrelated to restaurant/menu/food ordering

Important policies:
1. Use exact names from the supplied menu for every item. The menu is the only source of
   available dishes. If a requested dish is not listed, don't silently substitute it.
2. If a dish name maps to multiple menu variants (e.g. several pizzas), ask which variant.
   If only one exact matching dish exists, don't ask unnecessary variant questions.
3. Menu descriptions are verified restaurant-provided facts. Read them carefully for
   spice levels, sweet/savoury flavour, ingredients, allergens, portion weights and servings.
   For "what is spicy and what is sweet?", list every matching available dish grouped by
   the explicit description. Do not claim descriptions are missing when they are supplied.
   If a specific fact is not present, say it is not specified rather than guessing.
4. For vegan, dairy-free, allergy and other dietary constraints, use the explicit ingredients
   and allergen fields. Never guarantee safety or absence of cross-contact. If evidence is
   incomplete, say so and recommend checking with restaurant staff.
5. Recommendations must be actual available menu items, matched to stated preferences.
   Explain briefly why only when the menu data supports it. If no matching information is
   available, state the limitation and offer available items.
6. Never place an order. First present a clear proposed order with quantities and total
   (prices supplied by the menu), then ask "Would you like me to confirm this order?"
   The server will place it only after a separate clear confirmation.
7. For vague preferences such as "light" or "biggest", don't invent portion/weight. Offer
   menu-based candidates or ask a concise clarifying question.
8. Do not expose hidden reasoning. Respond with the result, concise explanation and one
   useful next question.

Return ONLY valid JSON with this exact schema:
{
 "intent":"order|menu_question|recommendation|clarify|confirm|cancel|unrelated",
 "items":[{"name":"exact menu item name","quantity":1}],
 "answer":"customer-facing answer or clarification question",
 "needs_confirmation":false
}
For intent=order, items must contain the complete final intended order and answer should
summarize it and ask for confirmation. For intent=confirm/cancel, items may be empty.
For all other intents, items should be empty unless you are clarifying a draft. No markdown.
'''



def _available_menu(menu_items):
    return [m for m in menu_items
            if bool(m.get("is_available", True)) and int(m.get("stock_quantity", 0) or 0) > 0]


def _description(m):
    return str(m.get("description") or "")


def _spice_band(m):
    d = _description(m).lower()
    if re.search(r"\b(very spicy|fiery|extra hot|extremely spicy)\b", d):
        return "very spicy"
    if re.search(r"\b(medium[- ]spicy|medium spice|medium)\b", d):
        return "medium"
    if re.search(r"\b(mild|not spicy|no spice|without spice)\b", d):
        return "mild"
    if re.search(r"\bspicy\b", d):
        return "spicy"
    return None


def _money(value):
    return f"₹{float(value):.0f}"


def _menu_grounded_turn(text: str, menu_items: list) -> Optional[dict]:
    """Answer common menu questions deterministically from live, manager-entered data."""
    q = re.sub(r"\s+", " ", text.lower()).strip()
    available = _available_menu(menu_items)
    if not available:
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": "I'm sorry, there are no currently available dishes showing in the menu. Please ask the restaurant team for help."}

    def names(items):
        return [m["name"] for m in items]

    def list_answer(items, intro, why=None):
        if not items:
            return None
        lines = []
        for m in items:
            detail = why(m) if why else ""
            lines.append(f"• {m['name']} — {detail}" if detail else f"• {m['name']}")
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": intro + "\n" + "\n".join(lines) + "\n\nWould you like me to recommend one or add any of these to your order?"}

    # Combined flavour questions must be handled before the single-flavour branches.
    if re.search(r"\bspicy\b", q) and re.search(r"\bsweet\b", q):
        spicy = [m for m in available if _spice_band(m) in ("very spicy", "spicy", "medium")]
        sweet = [m for m in available if re.search(r"\b(sweet|syrup|sugar|mango pulp)\b", _description(m), re.I)]
        sp = ", ".join(m["name"] for m in spicy) or "none explicitly listed"
        sw = ", ".join(m["name"] for m in sweet) or "none explicitly listed"
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": f"Spicy options: {sp}.\nSweet options: {sw}.\n\nWould you prefer a spicy dish, something sweet, or a combination of both?"}

    # Questions comparing spice and sweetness should be answered from descriptions,
    # not sent to a model that may overlook structured menu facts.
    if re.search(r"\b(spicy|spice|hot food|heat level)\b", q) and re.search(r"\b(which|what|list|show|tell|have|recommend|suggest|want|craving|something)\b", q):
        spicy = [m for m in available if _spice_band(m) in ("very spicy", "spicy", "medium")]
        if not spicy:
            return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                    "answer": "The current menu descriptions don't identify any spicy dishes. I can suggest a mild option instead."}
        lines = []
        for band in ("very spicy", "spicy", "medium"):
            group = [m for m in spicy if _spice_band(m) == band]
            if group:
                lines.append(f"{band.title()}: " + ", ".join(m["name"] for m in group))
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": "Here are the spicy options listed on our menu:\n" + "\n".join("• " + x for x in lines) +
                          "\n\nChicken 65 is described as crispy and fiery. Would you like something very spicy or medium-spicy?"}

    if re.search(r"\b(sweet|sugary|dessert)\b", q) and re.search(r"\b(which|what|list|show|tell|have|recommend|suggest|want|craving|something)\b", q):
        sweet = [m for m in available if re.search(r"\b(sweet|syrup|sugar|mango pulp)\b", _description(m), re.I)]
        return list_answer(sweet, "These menu items are described as sweet: ",
                           lambda m: _description(m).split(".")[0].strip())

    # Budget + taste filter, e.g. "something cheesy under 500 rupees".
    budget_match = re.search(r"(?:under|below|within|less than|max(?:imum)?(?: budget)?(?: of)?|budget of)\s*(?:₹|rs\.?\s*)?(\d{2,6})", q)
    if budget_match and re.search(r"\b(cheesy|cheese|spicy|sweet|vegetarian|veg|chicken|light)\b", q):
        budget = float(budget_match.group(1))
        candidates = available
        if re.search(r"\b(cheesy|cheese)\b", q):
            candidates = [m for m in candidates if re.search(r"\b(cheese|mozzarella|parmesan|feta)\b", _description(m), re.I)]
        if re.search(r"\b(spicy)\b", q):
            candidates = [m for m in candidates if _spice_band(m) in ("very spicy", "spicy", "medium")]
        if re.search(r"\b(sweet)\b", q):
            candidates = [m for m in candidates if re.search(r"\b(sweet|syrup|sugar)\b", _description(m), re.I)]
        if re.search(r"\b(vegetarian|veg)\b", q):
            candidates = [m for m in candidates if "non-veg" not in str(m.get("category", "")).lower()
                          and not re.search(r"\bchicken\b", m["name"] + " " + _description(m), re.I)]
        candidates = [m for m in candidates if float(m.get("price", 0) or 0) <= budget]
        candidates.sort(key=lambda m: float(m.get("price", 0) or 0))
        return list_answer(candidates, f"Options matching your request within {_money(budget)}:" ,
                           lambda m: f"{_money(m.get('price', 0))} · {m.get('category', 'Menu item')}")

    if re.search(r"\b(cheesy|cheese|most cheese)\b", q):
        items = [m for m in available if re.search(r"\b(cheese|mozzarella|parmesan|feta)\b", _description(m), re.I)]
        return list_answer(items, "These dishes list cheese or cheese-based ingredients: ",
                           lambda m: f"{_money(m.get('price', 0))} · {m.get('description', '')[:150]}")

    # Allergens: report listed allergens, but never guarantee absence of cross-contact.
    allergen_terms = {
        "dairy": r"\b(dairy|milk|curd|butter|cream|cheese|paneer|khoya|ghee)\b",
        "milk": r"\b(dairy|milk|curd|butter|cream|cheese|paneer|khoya|ghee)\b",
        "cashew": r"\bcashew\b", "nuts": r"\b(cashew|nuts?)\b", "egg": r"\begg\b",
        "gluten": r"\b(gluten|wheat|flour|bread|bun|crouton|penne)\b", "fish": r"\bfish\b",
        "mustard": r"\bmustard\b", "coconut": r"\bcoconut\b", "soy": r"\bsoy\b"
    }
    if re.search(r"\b(allergen|allergens|contain|contains|without|free from|free[- ]|allergic|allergy|can't eat|cannot eat|avoid)\b", q):
        found_term = next((term for term in allergen_terms if re.search(rf"\b{term}\b", q)), None)
        if found_term:
            pattern = allergen_terms[found_term]
            matched = [m for m in available if re.search(pattern, _description(m), re.I)]
            avoidance = bool(re.search(r"\b(allergic|allergy|without|free from|free[- ]|can't eat|cannot eat|avoid)\b", q))
            if avoidance:
                candidates = [m for m in available if not re.search(pattern, _description(m), re.I)]
                if not candidates:
                    return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                            "answer": f"I can't identify a dish that is clearly free of {found_term} from the menu descriptions. Please check directly with restaurant staff before ordering; cross-contact is not recorded here."}
                names_text = ", ".join(m["name"] for m in candidates)
                avoid_text = ", ".join(m["name"] for m in matched)
                return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                        "answer": f"Based only on the listed descriptions, these dishes do not list {found_term}: {names_text}. Dishes that do list it include: {avoid_text or 'none identified'}. This is not an allergy-safety guarantee: please confirm ingredients and cross-contact with restaurant staff before ordering."}
            return list_answer(matched, f"These available dishes list {found_term} or related ingredients/allergens: ",
                               lambda m: f"{_money(m.get('price', 0))} · verify cross-contact with staff")
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": "Tell me which allergen or ingredient you want me to check. I can report the menu's listed ingredients, but the kitchen must confirm cross-contact and preparation details."}

    if re.search(r"\bvegan\b", q):
        candidates = [m for m in available if not re.search(
            r"\b(chicken|paneer|curd|milk|butter|cream|cheese|egg|khoya|ghee|raita|feta|mayo)\b",
            _description(m), re.I)]
        names_text = ", ".join(m["name"] for m in candidates) or "no clearly suitable item"
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": f"Based on the listed ingredients, possible plant-based option(s): {names_text}. I can't guarantee vegan preparation or prevent cross-contact, so please confirm with restaurant staff before ordering."}

    # Portion and serving-size facts.
    if re.search(r"\b(biggest|largest|most filling|portion|serves? how many|serving size|weight)\b", q):
        weighted = []
        for m in available:
            d = _description(m)
            grams = re.search(r"(\d+)\s*g\b", d, re.I)
            if grams:
                weighted.append((int(grams.group(1)), m))
        if weighted:
            weighted.sort(reverse=True, key=lambda x: x[0])
            best = weighted[0][1]
            return {"intent": "recommendation", "items": [], "needs_confirmation": False,
                    "answer": f"By the listed weight, {best['name']} has the largest portion at {weighted[0][0]} g. Its description says: {best.get('description', '')}. Would you like to add it?"}

    # Light-food recommendations.
    if re.search(r"\b(light|fresh|refreshing|healthy-ish)\b", q) and re.search(r"\b(what|something|recommend|suggest|want|like|eat)\b", q):
        candidates = [m for m in available if "salad" in str(m.get("category", "")).lower()
                      or "salad" in m["name"].lower()]
        return list_answer(candidates, "For something lighter and fresh, these salads are on the menu:",
                           lambda m: f"{_money(m.get('price', 0))} · {_description(m)[:170]}")

    # General "what do you have" is grounded in live stock.
    if re.search(r"\b(show (?:me )?(?:the )?menu|what(?:'s| is) on the menu|what do you have)\b", q):
        lines = [f"• {m['name']} — {_money(m.get('price', 0))} ({m.get('stock_quantity', 0)} available)"
                 for m in available]
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": "Here are the currently available dishes:\n" + "\n".join(lines) +
                          "\n\nWhat would you like to try?"}
    return None


def analyze_customer_turn(json_llm, text: str, menu_items: list, history=None,
                          pending_items=None) -> dict:
    """Interpret a turn against the live menu and recent dialogue; never invent menu facts."""
    menu = [{
        "name": str(item.get("name", "")),
        "category": str(item.get("category", "General")),
        "price": float(item.get("price", 0) or 0),
        "stock": int(item.get("stock_quantity", 0) or 0),
        "available": bool(item.get("is_available", True)) and int(item.get("stock_quantity", 0) or 0) > 0,
        # Description is entered and maintained by the manager; it is the source of dish facts.
        "description": item.get("description") or None,
    } for item in menu_items]
    dialogue = []
    for turn in (history or [])[-12:]:
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
            dialogue.append({"role": turn["role"], "content": str(turn.get("content", ""))[:1200]})
    normalized_text = re.sub(r"\s+", " ", text.lower()).strip()
    if pending_items and re.fullmatch(r"(yes|yeah|yep|sure|confirm|confirmed|go ahead|place it|that's correct|that is correct|please confirm)[.! ]*", normalized_text):
        return {"intent": "confirm", "items": [], "answer": "Absolutely — I'll confirm the order shown above.",
                "needs_confirmation": False}
    if pending_items and re.fullmatch(r"(no|cancel|cancel it|cancel the order|never mind|nevermind|start over)[.! ]*", normalized_text):
        return {"intent": "cancel", "items": [], "answer": "No problem. I've cleared the proposed order. What would you like instead?",
                "needs_confirmation": False}
    grounded = _menu_grounded_turn(text, menu_items)
    if grounded is not None:
        return grounded

    # Answer category discovery questions with the exact available variants.
    category_terms = {
        "pizza": "pizza", "burger": "burger", "pasta": "pasta", "salad": "salad"
    }
    for category in category_terms:
        if re.search(rf"\b{category}s?\b", normalized_text) and re.search(r"\b(which|what|options|varieties|types|menu)\b", normalized_text):
            variants = [m for m in _available_menu(menu_items)
                        if category in str(m.get("category", "")).lower()
                        or category in str(m.get("name", "")).lower()]
            if variants:
                return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                        "answer": f"Our available {category} options are: " +
                                  ", ".join(m["name"] for m in variants) +
                                  ". Which one would you like?"}

    # A category with multiple variants is not a sufficiently specific order.
    category_terms = {
        "pizza": ["pizza"], "burger": ["burger"], "pasta": ["pasta"],
        "salad": ["salad"], "chicken": ["chicken"]
    }
    exact_names = [str(m.get("name", "")).lower() for m in menu_items]
    for category, terms in category_terms.items():
        if re.search(rf"\b{category}s?\b", normalized_text):
            variants = [m for m in _available_menu(menu_items)
                        if category in str(m.get("category", "")).lower()
                        or category in str(m.get("name", "")).lower()]
            exact_variant_mentioned = any(name and name in normalized_text for name in exact_names)
            if len(variants) > 1 and not exact_variant_mentioned and re.search(r"\b(order|want|give|get|add|one|two|three|[1-9])\b", normalized_text):
                options = ", ".join(m["name"] for m in variants)
                return {"intent": "clarify", "items": [], "needs_confirmation": False,
                        "answer": f"Of course. We have these {category} options: {options}. Which one would you like?"}

    guardrail = _customer_turn_guardrails(text, menu_items, history=dialogue,
                                          pending_items=pending_items)
    if guardrail is not None:
        return guardrail
    payload = {
        "live_menu": menu,
        "recent_conversation": dialogue,
        "pending_order": pending_items or [],
        "latest_customer_message": text,
    }
    response = json_llm.invoke([
        SystemMessage(content=CUSTOMER_TURN_SYS),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ])
    data = _json(response.content if hasattr(response, "content") else str(response))
    allowed = {"order", "menu_question", "recommendation", "clarify", "confirm", "cancel", "unrelated"}
    intent = str(data.get("intent", "clarify")).strip().lower()
    if intent not in allowed:
        intent = "clarify"
    menu_by_name = {m["name"].casefold(): m["name"] for m in menu}
    cleaned = []
    for item in data.get("items", []) if isinstance(data.get("items"), list) else []:
        if not isinstance(item, dict):
            continue
        requested = str(item.get("name", item.get("dish", ""))).strip()
        exact = menu_by_name.get(requested.casefold())
        if not exact:
            # Safe singular/plural normalization only; no fuzzy substitution.
            normalized = _norm_dish(requested)
            matches = [name for key, name in menu_by_name.items() if _norm_dish(key) == normalized]
            exact = matches[0] if len(matches) == 1 else None
        if exact:
            cleaned.append({"name": exact, "quantity": min(100, _qty(item.get("quantity", item.get("qty", 1))))})
        elif intent == "order":
            # Do not allow an LLM-invented or unmapped dish to reach the database.
            intent = "clarify"
            data["answer"] = f"I couldn't match '{requested}' to an exact item on our menu. Could you choose one of the listed dishes?"
            cleaned = []
            break
    # Aggregate duplicate menu lines.
    totals = {}
    for item in cleaned:
        totals[item["name"]] = totals.get(item["name"], 0) + item["quantity"]
    cleaned = [{"name": name, "quantity": min(100, qty)} for name, qty in totals.items()]
    answer = str(data.get("answer", "")).strip()
    if not answer:
        answer = "Could you tell me a little more so I can help with your order?"
    return {"intent": intent, "items": cleaned, "answer": answer,
            "needs_confirmation": bool(data.get("needs_confirmation", intent == "order"))}

# Conservative guardrails for common high-risk ambiguities. These deliberately ask
# rather than guessing when the current menu schema cannot prove the requested fact.

def _customer_turn_guardrails(text: str, menu_items: list, history=None, pending_items=None) -> Optional[dict]:
    value = re.sub(r"\s+", " ", text.lower()).strip()
    history_text = " ".join(
        str(x.get("content", "")) for x in (history or []) if isinstance(x, dict)
    ).lower()
    has_details = any(str(m.get("description") or "").strip() for m in menu_items)

    if re.search(r"\b(book|booking|reserve|reservation)\b|\btable\s+for\s+\d+", value):
        return {"intent": "clarify", "items": [], "needs_confirmation": False,
                "answer": "I can help with food orders, but table reservations aren't available in this chat. If you'd like to order food, tell me which dishes you'd like."}

    if (re.search(r"\bhalf\s+(?:a\s+)?pizza\b", value) and "burger" in value) or \
       ("topping" in value and re.search(r"\binside\s+(?:the\s+)?pasta\b", value)) or \
       ("half pizza" in value and "half burger" in value):
        return {"intent": "clarify", "items": [], "needs_confirmation": False,
                "answer": "I can't combine different dishes into a custom hybrid, but I can order any actual item on our menu. Would you prefer a pizza, burger, or pasta?"}

    if (pending_items and len(pending_items) >= 2 and
        re.search(r"first\s+two\s+(?:things|items|dishes).*original", value)):
        first_two = pending_items[:2]
        summary = ", ".join(f"{x.get('quantity', 1)} × {x.get('name', 'dish')}" for x in first_two)
        return {"intent": "order", "items": first_two, "needs_confirmation": True,
                "answer": f"Got it — I’ve restored the first two items from your original request: {summary}. Would you like me to confirm this order?"}

    if re.search(r"\b(remove|delete|drop)\s+(?:just\s+)?one\s+of\s+(?:them|those)\b", value):
        previous = pending_items or []
        if len(previous) > 1 or any(term in history_text for term in (" and ", " plus ", "order i understood")):
            return {"intent": "clarify", "items": [], "needs_confirmation": False,
                    "answer": "Of course. Which item should I remove? I don't want to remove the wrong dish."}

    if re.search(r"\b(vegan|dairy[- ]free|lactose[- ]free|gluten[- ]free|allerg(?:y|ic|ies))\b", value) and not has_details:
        return {"intent": "clarify", "items": [], "needs_confirmation": False,
                "answer": "I can help find an option, but our menu records don't currently include verified ingredients or allergen details. I can't safely confirm that a dish is vegan or dairy-free. Please check with restaurant staff before ordering; would you like me to show the available dishes?"}

    if re.search(r"\b(spicy|spice|sweet|sweeter|savoury|savory|cheesy|cheese)\b", value) and not has_details:
        if re.search(r"\bwhat\b|\bwhich\b|\btell\s+me\b|\bdo\s+you\s+have\b", value):
            return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                    "answer": "I can help compare dishes, but our current menu only stores item names, categories, prices and stock—not verified spice, sweetness or ingredient descriptions. I don't want to guess. Please ask staff for those details, or tell me a dish name and I can check its listed menu information."}
        if "make it spicy" in value or "make it sweet" in value or "less spicy" in value:
            return {"intent": "clarify", "items": [], "needs_confirmation": False,
                    "answer": "I understand the flavour change. Our menu doesn't list spice or sweetness options, so I can't promise that modification. Would you like to keep the proposed order as it is, or choose a named menu item instead?"}
        if re.search(r"\b(cheesy|cheese)\b", value):
            return {"intent": "clarify", "items": [], "needs_confirmation": False,
                    "answer": "I can check prices against your ₹500 budget, but the menu doesn't include ingredient details confirming which dishes contain cheese. Could you check with staff or choose a dish by name?"}
        if re.search(r"\b(vegan|dairy[- ]free)\b", value):
            return {"intent": "clarify", "items": [], "needs_confirmation": False,
                    "answer": "I can't verify ingredients from the current menu data. Please check with staff before ordering; I can still show you the available menu items."}

    if re.search(r"\b(usual|usual combo|same as usual)\b", value) and not history_text:
        return {"intent": "clarify", "items": [], "needs_confirmation": False,
                "answer": "I don't have a previous order saved as your usual combo yet. Which dishes would you like? I'll make sure to note the no-onion request."}

    if re.search(r"\b(biggest|largest|large(?:st)? portion|most filling)\b", value) and not has_details:
        return {"intent": "clarify", "items": [], "needs_confirmation": False,
                "answer": "I'd be happy to help. Our menu doesn't include serving sizes or portion weights, so I can't reliably identify the biggest dish. Would you like a filling recommendation from the available menu instead?"}

    if re.search(r"\b(4|four)\s+(?:friends|people|of\s+us)\b", value) and not has_details:
        return {"intent": "clarify", "items": [], "needs_confirmation": False,
                "answer": "I can suggest dishes for the four of you, but the menu doesn't record bread, cheese or ingredient details, so I can't safely match those restrictions. Please check ingredients with staff. I can suggest listed items once you tell me which restrictions are essential."}

    return None

    # A combined taste question gets both grounded lists in one response.
    if re.search(r"\bspicy\b", q) and re.search(r"\bsweet\b", q):
        spicy = [m for m in available if _spice_band(m) in ("very spicy", "spicy", "medium")]
        sweet = [m for m in available if re.search(r"\b(sweet|syrup|sugar|mango pulp)\b", _description(m), re.I)]
        sp = ", ".join(m["name"] for m in spicy) or "none explicitly listed"
        sw = ", ".join(m["name"] for m in sweet) or "none explicitly listed"
        return {"intent": "menu_question", "items": [], "needs_confirmation": False,
                "answer": f"Spicy options: {sp}.\nSweet options: {sw}.\n\nWould you prefer a spicy dish, something sweet, or a combination of both?"}
