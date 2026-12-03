"""Part A, Task 4 - a small, dependency-free record validator.

validate_record(record, schema) returns a list of (field, rule) pairs, one for every rule a field breaks.
It never normalises a value: "One-Year" is NOT "one-year", so it is reported as an `allowed` violation.
"""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(value):
    """Empty after trimming, or one of the placeholder strings NA / null / None."""
    return value is None or str(value).strip() in MISSING_TOKENS


def safe_int(value):
    """int(value), or None if it cannot be converted. One bad value never crashes the run."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


CONVERTERS = {"int": safe_int, "float": safe_float, "str": lambda v: v if isinstance(v, str) else None}


def validate_record(record, schema):
    """Check one record (a dict of strings) against the schema. Returns [(field, rule), ...]."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)

        # 1. required - a missing value stops further checks on this field
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue

        # 2. type
        converted = CONVERTERS[rules["type"]](value)
        if converted is None:
            problems.append((field, "type"))
            continue

        # 3. min, max, allowed - in that order
        if "min" in rules and converted < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
