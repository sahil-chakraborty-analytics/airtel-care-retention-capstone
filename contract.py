"""Part E1, Task 1 - ONE contract for the ticket extraction, used twice: to write the prompt and to check the reply.

There is no second copy of the allowed values anywhere: build_prompt() serialises CONTRACT and check()
reads the same CONTRACT. parse() is strict and never repairs a reply (a ```json fence is a parse failure).
"""
import json

CONTRACT = {
    "reasoning":        {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name":    {"type": "string", "nullable": True},
    "product":          {"type": "string", "nullable": True},
    "issue_type":       {"type": "string", "nullable": False,
                         "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency":          {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr":       {"type": "number", "nullable": True, "note": "a boolean is not a number"},
}

INSTRUCTION = "Write only valid JSON following this contract"


def clean_for_prompt(text):
    """Drop shouting punctuation and collapse whitespace: fewer characters sent, same meaning."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract, optional feedback, and LAST the line MESSAGE: <text>.

    The model reads everything after the last 'MESSAGE:' as the customer's text, so the feedback must
    come before it.
    """
    lines = [INSTRUCTION, json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict: json.loads, and the result must be a JSON object. Raises ValueError otherwise."""
    obj = json.loads(raw)                      # json.JSONDecodeError is a subclass of ValueError
    if not isinstance(obj, dict):
        raise ValueError("reply is JSON but not an object")
    return obj


def _type_ok(value, expected):
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "number":                   # bool is a subclass of int in Python, so exclude it
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    """Return the list of problems (missing keys, wrong types, values outside the allowed lists)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s, got %r" % (key, rule["type"], value))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s, got %r" % (key, ", ".join(rule["allowed"]), value))
    return problems
