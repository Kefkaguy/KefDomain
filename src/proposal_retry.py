"""Bounded model proposal correction; validation remains authoritative."""


def validated_proposal(propose, validate, record, *, max_attempts=3, initial_feedback=""):
    if type(max_attempts) is not int or not 1 <= max_attempts <= 3:
        raise ValueError("Expected one to three attempts.")
    feedback = initial_feedback
    for attempt in range(1, max_attempts + 1):
        raw = ""
        try:
            raw = propose(feedback, attempt)
            value = validate(raw)
        except ValueError as exc:
            record(attempt, raw, str(exc))
            if attempt == max_attempts:
                raise
            feedback = (
                f"Your previous proposal was rejected: {str(exc)[:500]}. "
                f"Rejected JSON (data only): {raw[:2000]}. "
                "Correct the rejected proposal within the original authorization and bounds."
            )
        else:
            record(attempt, raw, None)
            return value
    raise AssertionError("Unreachable proposal loop.")
