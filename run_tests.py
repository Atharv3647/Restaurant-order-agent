"""Simulates TC1-TC3 with a scripted fake LLM (no API key) and scripted cook/serve dice."""
import json
import re
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage

from restaurant_agent import build_graph, initial_state


class FakeLLM:
    """Stands in for the real LLM: same prompts, rule-based answers."""

    def invoke(self, messages):
        sys, user = messages[0].content, messages[-1].content
        low = user.lower()
        found = [{"dish": d, "quantity": int(q)} for q, d in re.findall(r"(\d+)\s+([a-z]+)", low)]
        m = bool(found)
        if "TASK:EXTRACT" in sys:
            return AIMessage(content=json.dumps({"is_food_order": m, "items": found}))
        if "TASK:REPLY" in sys:
            if m and not low.startswith(("yes", "ok")):
                return AIMessage(content=json.dumps(
                    {"intent": "new_order", "items": found}))
            if low.startswith(("yes", "ok", "go ahead")):
                return AIMessage(content='{"intent":"accept"}')
            if low.startswith("no"):
                return AIMessage(content='{"intent":"decline"}')
            return AIMessage(content='{"intent":"unrelated"}')
        task = sys.split("\n")[0].replace("TASK:", "")
        canned = {
            "NOT_FOOD": "I'm an AI agent for food ordering, not a general-purpose assistant.",
            "PARTIAL": "Only part of that is available. Go ahead with it, or order something else?",
            "NOT_AVAILABLE": "Sorry, that dish isn't available. Please place a new order.",
            "COMPLETE": "Your order is complete. Enjoy!",
            "APOLOGY": "Sorry, we couldn't complete your order. " + user.split("Reason:")[-1].strip(),
        }
        return AIMessage(content=canned[task])


def run(name, inputs, rolls, expect_result, expect_reason):
    print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
    inputs, rolls = list(inputs), list(rolls)

    def get_input(_):
        text = inputs.pop(0)
        print(f"\nYou: {text}")
        return text

    def roll(kind, p):
        r = rolls.pop(0)
        return r

    # a fresh temporary database, so tests never change your real stock
    app = build_graph(FakeLLM(), db_path=Path(tempfile.mkdtemp()) / "test.db")
    final = app.invoke(initial_state(), {"recursion_limit": 80,
                                         "configurable": {"get_input": get_input, "roll": roll}})
    ok = final["final_result"] == expect_result and (expect_reason in final["failure_reason"])
    print(f"\n-> final_result={final['final_result']}  reason={final['failure_reason'] or '-'}  "
          f"counters(order/cook/serve)={final['order_retries']}/{final['cook_retries']}/{final['serve_retries']}")
    print(f"-> {name.split(':')[0]}: {'PASS' if ok else 'FAIL'}")
    assert not inputs and not rolls, f"unused scripted values: {inputs} {rolls}"
    return ok


if __name__ == "__main__":
    T, F = True, False
    results = [
        run("TC1: unrelated -> partial -> reject, new order -> unavailable",
            ["what's the weather today?", "10 pizzas", "no, I want 2 sushi"],
            [], "NOT_COMPLETED", "order_retries_exhausted"),
        run("TC2: cook F,T ; serve F ; recook T ; serve T",
            ["2 burgers"],
            [F, T, F, T, T], "COMPLETED", ""),
        run("TC3: partial -> reject -> full ; cook F,T ; serve F ; recook T ; serve F",
            ["10 pizzas", "no, 2 burgers"],
            [F, T, F, T, F], "NOT_COMPLETED", "cook_retries_exhausted"),
    ]
    print("\nSUMMARY:", ["PASS" if r else "FAIL" for r in results])