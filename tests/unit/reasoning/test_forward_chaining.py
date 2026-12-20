import pytest

from reasoning.forward_chaining import (
    Rule,
    ForwardChainingEngine
)


# ==================================================
# 1. SHARED RULE CREATION HELPER
# ==================================================

def create_rule(rule_id, conditions, conclusions):

    return Rule(
        rule_id=rule_id,
        name=f"Test rule {rule_id}",
        conditions=frozenset(conditions),
        conclusions=frozenset(conclusions),
        explanation=f"Explanation for {rule_id}"
    )


# ==================================================
# 2. BASIC RULE EXECUTION
# ==================================================

def test_single_rule_inference():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    assert "B" in result["inferred_facts"]

    assert set(result["final_facts"]) == {"A", "B"}

    assert result["number_of_rules_fired"] == 1

    assert result["rules_fired"] == ["T01"]


def test_rule_with_multiple_conditions():

    rules = [
        create_rule("T01", {"A", "B"}, {"C"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A", "B"})

    assert "C" in result["inferred_facts"]

    assert result["number_of_rules_fired"] == 1


def test_rule_with_missing_conditions():

    rules = [
        create_rule("T01", {"A", "B"}, {"C"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    assert "C" not in result["final_facts"]

    assert result["number_of_rules_fired"] == 0


# ==================================================
# 3. MULTI-STAGE FORWARD CHAINING
# ==================================================

def test_multiple_stage_inference():

    rules = [
        create_rule("T01", {"A"}, {"B"}),
        create_rule("T02", {"B"}, {"C"}),
        create_rule("T03", {"C"}, {"D"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    assert set(result["inferred_facts"]) == {
        "B", "C", "D"
    }

    assert set(result["final_facts"]) == {
        "A", "B", "C", "D"
    }

    assert result["number_of_rules_fired"] == 3

    assert result["rules_fired"] == [
        "T01", "T02", "T03"
    ]

    # Three inference iterations and one
    # final termination check.
    assert result["iterations"] == 4


def test_independent_rule_execution():

    rules = [
        create_rule("T01", {"A"}, {"B"}),
        create_rule("T02", {"A"}, {"C"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    assert set(result["inferred_facts"]) == {
        "B", "C"
    }

    assert result["number_of_rules_fired"] == 2


def test_rule_with_multiple_conclusions():

    rules = [
        create_rule(
            "T01",
            {"A"},
            {"B", "C", "D"}
        )
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    assert set(result["inferred_facts"]) == {
        "B", "C", "D"
    }

    assert result["number_of_rules_fired"] == 1


# ==================================================
# 4. EMPTY INPUT AND TERMINATION
# ==================================================

def test_empty_initial_facts():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer(set())

    assert result["initial_facts"] == []

    assert result["inferred_facts"] == []

    assert result["final_facts"] == []

    assert result["number_of_rules_fired"] == 0


def test_empty_rule_collection():

    engine = ForwardChainingEngine([])

    result = engine.infer({"A"})

    assert result["inferred_facts"] == []

    assert result["final_facts"] == ["A"]

    assert result["number_of_rules_fired"] == 0


def test_circular_rules_terminate():

    rules = [
        create_rule("T01", {"A"}, {"B"}),
        create_rule("T02", {"B"}, {"A"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    assert set(result["final_facts"]) == {
        "A", "B"
    }

    assert result["inferred_facts"] == ["B"]

    assert result["number_of_rules_fired"] == 1

    assert result["iterations"] == 2


def test_existing_conclusion_does_not_fire_rule():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A", "B"})

    assert result["inferred_facts"] == []

    assert result["number_of_rules_fired"] == 0


# ==================================================
# 5. RULE VALIDATION
# ==================================================

def test_duplicate_rule_ids_rejected():

    rules = [
        create_rule("T01", {"A"}, {"B"}),
        create_rule("T01", {"B"}, {"C"})
    ]

    with pytest.raises(ValueError):

        ForwardChainingEngine(rules)


# ==================================================
# 6. INPUT PRESERVATION
# ==================================================

def test_original_facts_not_modified():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    initial_facts = {"A"}

    engine.infer(initial_facts)

    assert initial_facts == {"A"}


def test_duplicate_initial_facts_removed():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer(["A", "A", "A"])

    assert result["initial_facts"] == ["A"]

    assert set(result["final_facts"]) == {
        "A", "B"
    }


# ==================================================
# 7. INFERENCE TRACE AND EXPLAINABILITY
# ==================================================

def test_inference_trace_structure():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    trace = result["inference_trace"]

    assert len(trace) == 1

    assert trace[0]["iteration"] == 1

    assert trace[0]["rule_id"] == "T01"

    assert trace[0]["rule_name"] == "Test rule T01"

    assert trace[0]["matched_conditions"] == ["A"]

    assert trace[0]["inferred_facts"] == ["B"]

    assert trace[0]["explanation"] == (
        "Explanation for T01"
    )


def test_multi_stage_inference_trace():

    rules = [
        create_rule("T01", {"A"}, {"B"}),
        create_rule("T02", {"B"}, {"C"}),
        create_rule("T03", {"C"}, {"D"})
    ]

    engine = ForwardChainingEngine(rules)

    result = engine.infer({"A"})

    trace = result["inference_trace"]

    assert len(trace) == 3

    assert [
        item["iteration"] for item in trace
    ] == [1, 2, 3]

    assert [
        item["rule_id"] for item in trace
    ] == ["T01", "T02", "T03"]


# ==================================================
# 8. ENGINE REUSABILITY
# ==================================================

def test_engine_does_not_retain_previous_facts():

    rules = [
        create_rule("T01", {"A"}, {"B"})
    ]

    engine = ForwardChainingEngine(rules)

    first_result = engine.infer({"A"})

    second_result = engine.infer({"X"})

    assert "B" in first_result["final_facts"]

    assert second_result["final_facts"] == ["X"]

    assert second_result["inferred_facts"] == []

    assert second_result["number_of_rules_fired"] == 0


# ==================================================
# 9. DETERMINISTIC INFERENCE
# ==================================================

def test_repeated_inference_is_deterministic():

    rules = [
        create_rule("T01", {"A"}, {"B"}),
        create_rule("T02", {"B"}, {"C"})
    ]

    engine = ForwardChainingEngine(rules)

    first = engine.infer({"A"})

    second = engine.infer({"A"})

    assert first == second