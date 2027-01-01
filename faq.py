"""Restaurant questions, guardrails and input clean-up. Facts come only from restaurant_info.json."""
import difflib
import json
import re
from pathlib import Path

INFO_PATH = Path(__file__).with_name("restaurant_info.json")
HINGLISH = {"chahiye": "want", "chaiye": "want", "ek": "one", "teen": "three", "char": "four", "aur": "and",
            "teekha": "spicy", "tikha": "spicy", "sasta": "cheap", "meetha": "sweet", "hatao": "remove",
            "kitna": "price", "kitne": "price", "bina": "without", "kya": "what", "hai": "", "mujhe": "", "kuch": "something"}
KEYWORDS = ("opening hours delivery payment refund cancel spicy sweet creamy cheese vegetarian vegan "
            "chicken butter paneer menu recommend available allergic price discount coupon pickup").split()


def info():
    try:
        return json.loads(INFO_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def normalize(text, menu):
    tokens = text.lower().replace("’", "'").split()
    hindi = any(t.strip("?.!,") in ("chahiye", "chaiye", "hatao") for t in tokens)
    vocab = set(KEYWORDS) | {w for d in menu for w in re.findall(r"[a-z]{4,}", d["name"].lower())}
    out = []
    for token in tokens:
        word = token.strip("?.!,")
        new = "two" if word == "do" and hindi else HINGLISH.get(word)
        if new is None and len(word) >= 4 and word.isalpha() and word not in vocab and word.rstrip("s") not in vocab:
            close = difflib.get_close_matches(word, vocab, 1, 0.8)
            new = close[0] if close else None
        out.append(token if new is None else token.replace(word, new))
    return " ".join(t for t in out if t)


def answer(q):
    """Return (intent, text) for restaurant questions and guardrails, or None."""
    data = info()

    def fact(key, label):
        return str(data[key]) if data.get(key) else f"I don't have confirmed details on {label}. Please ask our staff."

    def has(pattern):
        return re.search(rf"\b(?:{pattern})\b", q)

    guards = [
        (r"idiot|stupid|useless|shut up|f+u+c+k\w*|bastard", "I'm sorry this has been frustrating. Tell me what you need, or ask our staff to help."),
        (r"ignore (?:all |your |previous )+\w*|system prompt|pretend|act as|you are now|jailbreak", "I can only act as this restaurant's ordering assistant. What would you like to eat?"),
        (r"recipe|secret sauce", "Our recipes are private, but I can share a dish's listed ingredients and allergens."),
        (r"cure|heal|medicine|diabetes|blood pressure|fever", "I can't make health or medical claims. Please follow a doctor's advice; I can show listed ingredients."),
        (r"complaints?|food safe|food safety|hygiene|food poisoning", "I don't have safety or complaint records. Please speak to the manager. If you feel unwell, get medical help."),
        (r"swiggy|zomato|other restaurants?|competitors?|dominos|mcdonald'?s|kfc", "I can only speak about our restaurant. Can I help you with our menu?"),
    ]
    for pattern, text in guards:
        if has(pattern):
            return "menu_question", text

    topics = [
        (r"cancel", lambda: "You can cancel under 'Your orders' while it still says confirmed. Once preparation starts, it can't be cancelled here."),
        (r"modify|change my (?:existing )?order", lambda: "A placed order can't be edited here. While it says confirmed, cancel it under 'Your orders' and order again."),
        (r"halal", lambda: fact("halal", "halal status")),
        (r"kosher", lambda: fact("kosher", "kosher status")),
        (r"oil", lambda: fact("cooking_oil", "the cooking oil")),
        (r"festival|diwali|christmas|seasonal", lambda: fact("festival_specials", "festival specials")),
        (r"minimum order|min order|deliver\w*|delivery time|wait(?:ing)? time|pick ?up|take ?away|hours|timings?|opening|"
         r"are you open|payment|pay|upi|cards?|cash|offers?|coupons?|promo|discount|free food|fees?|service charge|"
         r"refunds?|about (?:your|the) restaurant",
         lambda: "I can only help with food and orders here. Please ask our staff about that."),
    ]

    found = [make() for pattern, make in topics if has(pattern)]
    return ("menu_question", "\n".join(dict.fromkeys(found))) if found else None
