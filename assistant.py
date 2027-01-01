"""Customer chat. Code owns menu facts, allergies, cart and totals; the LLM only helps with unclear messages."""
import json
import re
from itertools import combinations_with_replacement

import faq

NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
NUM = r"\b(\d+|" + "|".join(NUMBERS) + r")\b"
DAIRY = r"dairy|milk|curd|butter|cream|cheese|paneer|khoya|ghee|mozzarella|parmesan|feta|raita|lassi"
MEAT = r"chicken|mutton|lamb|fish|prawn|meat|egg"
ALLERGENS = {"dairy": DAIRY, "gluten": r"gluten|wheat|flour|bread|bun|penne|naan|crouton",
             "egg": r"eggs?|mayo", "nut": r"nuts?|peanuts?|cashews?|almonds?|pistachios?",
             "fish": r"fish|anchov\w*", "soy": r"soya?", "mustard": "mustard", "sesame": "sesame"}
ALIASES = {"dairy": "dairy|milk|lactose", "gluten": "gluten|wheat", "egg": "eggs?",
           "nut": "nuts?|peanuts?|cashews?|almonds?", "fish": "fish", "soy": "soya?",
           "mustard": "mustard", "sesame": "sesame"}
STAFF = "Please confirm ingredients and cross-contact with our staff before ordering."
FILLER = set("add give get order want i id like ill have me my the some please of to more "
             "remove delete drop cancel instead also then actually and can could would x "
             "extra another one ones".split()) | set(NUMBERS)


def has(pattern, text):
    return bool(re.search(rf"\b(?:{pattern})\b", text, re.I))


def words(text):
    return [w[:-1] if w.endswith("s") and not w.endswith("ss") else w
            for w in re.findall(r"[a-z0-9]+", text.lower())]


def facts(d):
    return f"{d['name']} {d.get('description') or ''}"


def price(d):
    return float(d.get("price") or 0)


def money(x):
    return f"₹{x:.2f}".replace(".00", "")


def complete(d):
    """Dishes without a price or description are never suggested, ordered or called safe."""
    return price(d) > 0 and bool(str(d.get("description") or "").strip())


def in_stock(d):
    return bool(d.get("is_available", True)) and int(d.get("stock_quantity") or 0) > 0


def role(d):
    text = f"{d['name']} {d.get('category') or ''}"
    for name, pattern in (("drink", r"lassi|drinks?|beverages?|juice|soda"),
                          ("dessert", r"desserts?|jamun|ice ?cream"), ("bread", r"naan|roti|breads?")):
        if has(pattern, text):
            return name
    return "main"


def spice(d):
    t = facts(d).lower()
    if has("not spicy|no spice|mild", t):
        return 0
    if has("very spicy|fiery|extra hot", t):
        return 2
    return 1 if has("medium|spicy", t) else 0


def stated_allergies(messages):
    found = set()
    for m in messages:
        m = m.lower().replace("’", "'")
        for key, alias in ALIASES.items():
            if (has(rf"(?:allergic|intolerant) to [\w ,]*?(?:{alias})", m)
                    or has(rf"(?:{alias})[ -](?:allergy|free|intolerant)", m)
                    or has(rf"(?:can't|cannot) (?:eat|have) (?:any )?(?:{alias})", m)):
                found.add(key)
    return found


def conflicts(d, allergies):
    return sorted(a for a in allergies if has(ALLERGENS[a], facts(d)))


def diet_ok(d, allergies, veg=False, vegan=False):
    if (allergies or veg or vegan) and not complete(d):
        return False
    if conflicts(d, allergies):
        return False
    if (veg or vegan) and has(MEAT, facts(d)):
        return False
    return not (vegan and has(f"{DAIRY}|honey|mayo", facts(d)))


def reply(answer, intent="menu_question", items=None, **extra):
    return {"intent": intent, "items": items or [], "answer": answer, **extra}


def listing(intro, dishes, outro="Which one would you like?"):
    def short(d):
        text = str(d.get("description") or "").split("Allergens")[0].strip()
        return text if len(text) <= 90 else text[:90].rsplit(" ", 1)[0] + "…"
    lines = [f"• {d['name']} ({money(price(d))})" + (f": {short(d)}" if len(dishes) <= 5 else "") for d in dishes]
    return reply("\n".join([intro, *lines, outro]))


def find(phrase, menu):
    """Exact name wins; otherwise every remaining word must be in the dish name."""
    text = " ".join(words(phrase))
    exact = [d for d in menu if f" {' '.join(words(d['name']))} " in f" {text} "]
    if exact:
        longest = max(len(words(d["name"])) for d in exact)
        exact = [d for d in exact if len(words(d["name"])) == longest]
    wanted = {w for w in words(phrase) if w not in FILLER and not w.isdigit()}
    partial = [d for d in menu if wanted and wanted <= set(words(d["name"]))]
    # "burger" must list every burger, even if a dish is literally called "Burger"
    if len(wanted) == 1 and len(partial) > 1 and not any(len(words(d["name"])) > 1 for d in exact):
        return [d for d in partial if complete(d)] or partial
    return exact or partial


def edit_cart(text, menu, cart, allergies, previous):
    """Apply add/remove requests in order. Returns None if this is not a cart request."""
    cart = dict(cart)
    notes, verb, touched = [], None, False
    waiting = re.search(r"for your (\d+)\?", previous)
    for clause in re.split(r"[.;,!]|\band\b|\bthen\b", text):
        if has("remove|delete|drop", clause):
            verb = "remove"
        elif has("add|give|get|order|want|i'd like|i will have|i'll have|make it", clause):
            verb = "add"
        action = verb or ("add" if waiting or re.match(rf"\s*{NUM}", clause) else None)
        if not action:
            continue
        unnamed = clause
        for d in menu:
            unnamed = re.sub(re.escape(d["name"].lower()), " item ", unnamed)
        number = re.search(NUM, unnamed)
        qty = (int(NUMBERS.get(number[1], number[1])) if number
               else int(waiting[1]) if waiting else 1)
        pool = [d for d in menu if d["name"] in cart] if action == "remove" else menu
        matches = find(clause, pool)
        if not matches:
            if action == "remove" and has("item|one of", clause) and cart:
                if len(cart) > 1:
                    return reply("Which item should I remove: " + ", ".join(cart) + "?", "clarify")
                matches = pool
            else:
                continue
        touched = True
        if len(matches) > 1:
            names = ", ".join(f"{d['name']} ({money(price(d))})" for d in matches if diet_ok(d, allergies))
            if not names:
                notes.append("None of those can be offered with your allergy. Please ask our staff.")
            else:
                ask = f" for your {qty}?" if action == "add" else " should I remove?"
                notes.append(f"Which one{ask} Options: {names}.")
            continue
        dish = matches[0]
        name = dish["name"]
        if action == "remove":
            left = cart.get(name, 0) - (qty if number else cart.get(name, 0))
            cart.pop(name, None)
            if left > 0:
                cart[name] = left
        elif conflicts(dish, allergies):
            notes.append(f"I haven't added {name}: its listing includes {', '.join(conflicts(dish, allergies))}, "
                         "which you told me you're allergic to.")
        elif not complete(dish) or (allergies and not diet_ok(dish, allergies)):
            notes.append(f"I can't add {name} because its menu details are incomplete. Please ask our staff.")
        elif cart.get(name, 0) + qty > min(int(dish.get("stock_quantity") or 0), faq.info().get("max_quantity_per_item") or 20) and in_stock(dish):
            limit = min(int(dish["stock_quantity"]), faq.info().get("max_quantity_per_item") or 20)
            notes.append(f"I can add up to {limit} × {name} here. For larger or advance orders, please ask our staff.")
        elif not in_stock(dish):
            notes.append(f"Sorry, {name} is sold out.")
        else:
            cart[name] = cart.get(name, 0) + qty
    if not touched:
        return None
    items = [{"name": n, "quantity": q} for n, q in cart.items()]
    note = "\n".join(notes)
    if items:
        return reply(note, "order", items, note=note)
    return reply(note or "Your order is now empty. What would you like instead?", "clarify", clear_pending=True)


def combo(dishes, people, budget):
    """One main per person, as varied as possible, plus one extra each if it fits."""
    mains = [d for d in dishes if role(d) == "main"]
    mains = [d for d in mains if not has("salads?", d["name"])] or mains
    options = [c for c in combinations_with_replacement(mains, people)
               if budget is None or sum(map(price, c)) <= budget]
    if not options:
        return []
    if budget is None:
        chosen = [min(mains, key=price)] * people
    else:
        chosen = list(max(options, key=lambda c: (len({d['name'] for d in c}), sum(map(price, c)))))
    extras = sorted((d for d in dishes if role(d) != "main"), key=price)
    for d in (extras[:1] * people):
        if budget is None or sum(map(price, chosen)) + price(d) <= budget:
            chosen.append(d)
    return chosen


def suggest(text, menu, allergies):
    veg = has("veg|vegetarian", text)
    vegan = has("vegan|plant[- ]based", text)
    dishes = [d for d in menu if in_stock(d) and complete(d) and diet_ok(d, allergies, veg, vegan)]
    warning = f"\n\n{STAFF}" if allergies or vegan else ""
    label = []
    tests = [("pizza", "pizzas?", lambda d: has("pizzas?", d["name"])),
             ("burger", "burgers?", lambda d: has("burgers?", d["name"])),
             ("pasta", "pastas?", lambda d: has("pastas?", d["name"])),
             ("salad", "salads?", lambda d: has("salads?", d["name"])),
             ("spicy", "spicy", lambda d: spice(d) >= 1),
             ("creamy", "creamy", lambda d: has("creamy|cream", facts(d)) and role(d) == "main"),
             ("cheesy", "cheese|cheesy", lambda d: has("cheese|cheesy|mozzarella|parmesan|feta", facts(d))),
             ("sweet", "sweet|dessert", lambda d: role(d) in ("dessert", "drink") and has("sweet|sugar|syrup|dessert", facts(d))),
             ("light", "light|healthy|healthier", lambda d: has("salads?", d["name"]))]
    for name, trigger, keep in tests:
        if has(trigger, text):
            dishes = [d for d in dishes if keep(d)]
            label.append(name)
    if has("less spicy|medium", text):
        dishes = [d for d in dishes if spice(d) < 2]
    budget = re.search(r"(?:under|below|within|budget(?: of)?|less than)\s*(?:₹|rs\.?\s*)?(\d+)", text)
    budget = float(budget[1]) if budget else None
    people = re.search(rf"(?:for|we are|we're)\s+{NUM}(?:\s+(?:people|persons|of us|friends))?", text)
    people = min(6, int(NUMBERS.get(people[1], people[1]))) if people else 1
    if has("meal|hungry|combo", text) or people > 1:
        chosen = combo(dishes, people, budget)
        if not chosen:
            return reply("I couldn't build a meal that fits all of that. Could you raise the budget or relax one preference?", "clarify")
        counts = {}
        for d in chosen:
            counts[d["name"]] = counts.get(d["name"], 0) + 1
        by_name = {d["name"]: d for d in chosen}
        lines = [f"• {q} × {n}: {money(q * price(by_name[n]))}" for n, q in counts.items()]
        return reply(f"Here's a meal idea for {people}:\n" + "\n".join(lines) +
                     f"\nTotal: {money(sum(map(price, chosen)))}\nTell me which items to add." + warning)
    if budget is not None:
        dishes = [d for d in dishes if price(d) <= budget]
    if not dishes:
        return reply("I couldn't find a listed dish matching all of that. Which preference matters most?" + warning, "clarify")
    if not vegan and not allergies:
        dishes = sorted(dishes, key=lambda d: (not has("cheap|affordable", text) and not has("|".join(label) or "x^", facts(d)), price(d)))
    everything = has("all|list|menu|options", text)
    intro = f"Here are some {' '.join(label) or 'available'} choices:"
    result = listing(intro, dishes if everything or vegan or allergies else dishes[:3])
    result["answer"] += warning
    return result


def analyze_customer_turn(json_llm, text, menu_items, history=None, pending_items=None):
    q = faq.normalize(text, menu_items)
    if not re.search(r"[a-z\u0900-\u097f]{2}", q) or not re.search(r"[aeiouy\u0900-\u097f]", q):
        return reply("I didn't catch that. Could you rephrase? For example: 'show me the menu'.", "clarify")
    history = [h for h in (history or []) if isinstance(h, dict)]
    if history and history[-1].get("role") == "user" and history[-1].get("content") == text:
        history = history[:-1]
    said = [str(h.get("content", "")) for h in history if h.get("role") == "user"]
    previous = next((str(h.get("content", "")) for h in reversed(history) if h.get("role") == "assistant"), "")
    allergies = stated_allergies(said + [q])
    menu = [d for d in menu_items if d.get("is_available", True)]
    cart = {i["name"]: int(i.get("quantity", 1)) for i in (pending_items or []) if i.get("name")}

    if re.fullmatch(r"(yes|yeah|yep|sure|ok|okay)?[, ]*(please )?(confirm|confirmed|place)?( it| the order| my order| order)?[.! ]*", q) and q:
        if not cart:
            return reply("There's no order waiting for confirmation. What would you like?", "clarify")
        bad = [d["name"] for d in menu if d["name"] in cart and conflicts(d, allergies)]
        if bad:
            return reply(f"Before I place this: {', '.join(bad)} conflicts with your allergy. Please remove it first.", "clarify")
        return reply("Confirming your order.", "confirm")
    if cart and re.fullmatch(r"(no|cancel|cancel (it|the order|my order)|never ?mind|start over)[.! ]*", q):
        return reply("Order cleared.", "cancel")
    if re.fullmatch(r"(hi|hello|hey|good (morning|evening))[.! ]*", q):
        return reply("Hello! Are you after something spicy, creamy, light or sweet? I can also suggest a meal within your budget.")
    if re.fullmatch(r"(thanks|thank you|bye)[.! ]*", q):
        return reply("You're welcome! Enjoy your meal.")
    known = faq.answer(q)
    if known:
        return reply(known[1], known[0])

    # "it" refers to the last single dish the customer named
    if has("it|that one", q) and not find(q, menu):
        for past in reversed(said):
            last = find(faq.normalize(past, menu_items), menu)
            if len(last) == 1:
                q = re.sub(r"\b(it|that one)\b", last[0]["name"].lower(), q)
                break
    q = re.sub(r"\b(?:change|replace|swap) (.+?) (?:to|with|for) (.+)", r"remove \1, add \2", q)
    if has("without|no onion|extra|less spicy|more spicy", q) and (cart or find(q, menu)) and not has("suggest|something|recommend", q):
        names = [d["name"] for d in find(q, menu)] or list(cart)
        spot = 1 if has("second", q) else 0 if has("first", q) else None
        if spot is not None and spot < len(cart):
            names = [list(cart)[spot]]
        return reply(f"For {', '.join(names)}: I can't confirm or save that change here. Please tell your server before it is prepared.", "clarify")
    if has("usual|same as last time", q):
        return reply("I don't have your past orders saved. Which dishes would you like?", "clarify")
    if has("what's good|what is good|best", q) and not has("cheese|cheesy|spicy|sweet", q):
        picks = faq.info().get("recommended") or []
        chosen = [d for d in menu if d["name"] in picks and in_stock(d) and diet_ok(d, allergies)]
        if chosen:
            return listing("Our recommendations:", chosen)
        return suggest("suggest", menu, allergies)
    if has("thing with|something with|dish with", q):
        wanted = re.findall(r"chicken|paneer|cheese|mushroom|butter|potato|rice", q)
        hits = [d for d in menu if wanted and complete(d) and in_stock(d) and diet_ok(d, allergies)
                and all(has("cheese|mozzarella|parmesan|feta" if w == "cheese" else w, facts(d)) for w in wanted)]
        if hits:
            return listing("Do you mean one of these?", hits[:4])
    named = find(q, menu)
    if named and has("available|do you have|in stock", q):
        return reply("\n".join(f"{d['name']}: {'available now' if in_stock(d) else 'sold out'}" for d in named))
    gone = find(q, [d for d in menu_items if not d.get("is_available", True)])
    if gone and not named:
        return reply(f"{gone[0]['name']} is no longer available. Would you like a suggestion instead?")
    if len(named) == 1 and has("vegetarian|veg|vegan", q) and has("is|does", q):
        d = named[0]
        if not complete(d):
            return reply(f"I can't verify that for {d['name']}. Please ask our staff.")
        ok = diet_ok(d, set(), veg=True, vegan=has("vegan", q))
        return reply(f"Based on its listing, {d['name']} is {'' if ok else 'not '}{'vegan' if has('vegan', q) else 'vegetarian'}. {STAFF}")
    if has("book|reserve|reservation", q):
        return reply("I can't book tables here, but I can help you order food.", "clarify")
    if has("not sure|help me decide|confused", q):
        return reply("Happy to help! Vegetarian or not, and what budget do you have in mind?", "clarify")

    if has("remove|delete", q) and not cart and not has("add|give|order|want", q):
        return reply("Your order is empty, so there's nothing to remove yet.", "clarify")

    # health conditions: no claims, just a few gentle listed options
    if has("acidity|acid reflux|gastric|heartburn|ulcer|upset stomach|stomach (?:ache|pain)", q):
        gentle = [d for d in menu if complete(d) and in_stock(d) and diet_ok(d, allergies) and spice(d) == 0
                  and not has("chill?i|tangy|lemon|tomato|fiery|fried|crispy|masala", facts(d))]
        gentle.sort(key=lambda d: (role(d) == "dessert", price(d)))
        note = "Sorry you're dealing with that. I can't say what will ease it, so please follow your doctor's advice."
        if not gentle:
            return reply(note + " Our staff can help you choose something plain.")
        return listing(note + " These are mild, with no chilli, tomato or lemon listed:", gentle[:3],
                       "Would you like one? Ask our staff for less butter or oil if that troubles you.")
    if (has("friends|family|expectations|birthday|celebrat\\w*|anniversary|first time", q) and not find(q, menu)
            and not has("suggest|recommend|something|add|order|under|budget|allergic|meal|menu", q)):
        return reply("Welcome, and great to have you and your company here! We'll do our best to make it a good one. "
                     "How many of you are there, veg or non-veg, and do you have a budget in mind?")

    # a dish name on its own means "add one" (the draft still needs confirmation)
    only = find(q, menu)
    if len(only) == 1 and "?" not in q and set(words(q)) <= set(words(only[0]["name"])) | FILLER:
        q = "add " + q

    asking = re.match(r"(what|which|does|do|is|are|how|tell|price)\b", q)
    if not asking and not has("suggest|recommend|something", q):
        edited = edit_cart(q, menu, cart, allergies, previous)
        if edited:
            return edited
    named = named if asking else []
    if len(named) == 1:
        d = named[0]
        if not complete(d):
            return reply(f"I don't have full details for {d['name']}. Please ask our staff.")
        return reply(f"{d['name']} ({money(price(d))}): {d['description']}" + (f"\n\n{STAFF}" if allergies else ""))
    if has("cheap|affordable|menu|suggest|recommend|something|spicy|creamy|cheese|cheesy|sweet|dessert|light|healthy|healthier|"
           "veg|vegetarian|vegan|hungry|meal|under|budget|allergic|allergy|eat|pizzas?|burgers?|pastas?|salads?", q):
        return suggest(q, menu, allergies)

    # Anything else: the model may only choose an intent and real dish names; code writes the reply.
    try:
        prompt = ('You route restaurant chat. Return only JSON: {"intent":"suggest"|"unrelated"|"unclear",'
                  '"preference":"words from: spicy creamy cheesy sweet light veg vegan meal"}')
        res = json_llm.invoke([("system", prompt), ("human", text)])
        data = json.loads(getattr(res, "content", res))
        if data.get("intent") == "unrelated":
            return reply("Happy to chat, though I'm best with food! Shall I suggest something, or show you the menu?", "unrelated")
        if data.get("intent") == "suggest":
            return suggest(str(data.get("preference", "")), menu, allergies)
    except Exception:
        pass
    return reply("I didn't quite get that. You can name a dish, ask for a suggestion, or tell me your budget.", "clarify")