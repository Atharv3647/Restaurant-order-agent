"""Measures how often Llama 3.2 extracts an order correctly. Run: python eval.py (needs Ollama)."""
from restaurant_agent import default_llm, parse_order

# (message, expected dishes); {} means "not a food order"
CASES = [
    ("2 burgers", {"burger": 2}), ("one pizza please", {"pizza": 1}),
    ("I want three salads", {"salad": 3}), ("can I get a burger", {"burger": 1}),
    ("pizza", {"pizza": 1}), ("give me 4 pizzas", {"pizza": 4}),
    ("I'd like a couple of burgers", {"burger": 2}), ("get me a salad", {"salad": 1}),
    ("10 burgers for the office", {"burger": 10}), ("half a dozen pizzas", {"pizza": 6}),
    ("could you send over five pasta", {"pasta": 5}), ("2 sushi", {"sushi": 2}),
    ("I am hungry, bring me two pizzas", {"pizza": 2}), ("BURGER x3", {"burger": 3}),
    ("two burgers and one pizza", {"burger": 2, "pizza": 1}),
    ("a salad and a pasta", {"salad": 1, "pasta": 1}),
    ("3 pizzas, 2 salads", {"pizza": 3, "salad": 2}),
    ("one of each: burger, pizza, salad", {"burger": 1, "pizza": 1, "salad": 1}),
    ("burger and salad please", {"burger": 1, "salad": 1}),
    ("4 burgers plus 4 salads", {"burger": 4, "salad": 4}),
    ("I'll have a pizza and also two burgers", {"pizza": 1, "burger": 2}),
    ("two pizzas and three tacos", {"pizza": 2, "taco": 3}),
    ("1 burger 1 burger", {"burger": 2}),
    ("for me a salad, for my friend two burgers", {"salad": 1, "burger": 2}),
    ("five salads and one pizza to go", {"salad": 5, "pizza": 1}),
    ("pasta, pizza and burger, two each", {"pasta": 2, "pizza": 2, "burger": 2}),
    ("I want 2 burgers, no wait, make it 3", {"burger": 3}),
    ("could I order seven burgers and a salad", {"burger": 7, "salad": 1}),
    ("a dozen burgers", {"burger": 12}), ("need 2 pizza asap", {"pizza": 2}),
    ("what is the weather today?", {}), ("who won the match?", {}),
    ("write me a python program", {}), ("hello", {}),
    ("what time do you close?", {}), ("tell me a joke", {}),
    ("how are you doing", {}), ("what is 2 plus 2", {}),
    ("book me a flight", {}), ("thanks, bye", {}),
]


def main():
    llm, correct = default_llm(format="json"), 0
    for text, expected in CASES:
        got = {i["dish"]: i["qty"] for i in parse_order(llm, text)}
        if got == expected:
            correct += 1
        else:
            print(f"WRONG: {text!r}\n  expected {expected}\n  got      {got}")
    print(f"\nAccuracy: {correct}/{len(CASES)} = {100 * correct / len(CASES):.1f}%")


if __name__ == "__main__":
    main()