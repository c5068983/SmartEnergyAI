from dataclasses import dataclass
from typing import FrozenSet


# ==================================================
# 1. RULE STRUCTURE
# ==================================================

@dataclass(frozen=True)
class Rule:
    """
    Represents an individual Forward Chaining rule.
    """

    rule_id: str

    name: str

    conditions: FrozenSet[str]

    conclusions: FrozenSet[str]

    explanation: str


# ==================================================
# 2. FORWARD CHAINING ENGINE
# ==================================================

class ForwardChainingEngine:

    def __init__(self, rules):

        self.rules = tuple(rules)

        rule_ids = [
            rule.rule_id for rule in self.rules
        ]

        if len(rule_ids) != len(set(rule_ids)):

            raise ValueError(
                "Duplicate rule IDs detected."
            )

    def infer(self, initial_facts):
        """
        Repeatedly evaluate rules until no additional
        facts can be inferred.
        """

        facts = set(initial_facts)

        original_facts = set(initial_facts)

        inference_trace = []

        fired_rules = []

        iteration = 0

        while True:

            iteration += 1

            snapshot = frozenset(facts)

            new_facts_found = False

            for rule in self.rules:

                # Check whether all conditions are satisfied
                if not rule.conditions.issubset(snapshot):

                    continue

                # Identify conclusions not already known
                new_facts = rule.conclusions - facts

                if not new_facts:

                    continue

                # Add newly inferred facts
                facts.update(new_facts)

                new_facts_found = True

                fired_rules.append(rule.rule_id)

                # Store the reasoning explanation
                inference_trace.append({

                    "iteration": iteration,

                    "rule_id": rule.rule_id,

                    "rule_name": rule.name,

                    "matched_conditions": sorted(
                        rule.conditions
                    ),

                    "inferred_facts": sorted(
                        new_facts
                    ),

                    "explanation": rule.explanation

                })

            # Stop when no additional facts are discovered
            if not new_facts_found:

                break

        return {

            "initial_facts": sorted(original_facts),

            "inferred_facts": sorted(
                facts - original_facts
            ),

            "final_facts": sorted(facts),

            "rules_fired": fired_rules,

            "number_of_rules_fired": len(fired_rules),

            "iterations": iteration,

            "inference_trace": inference_trace

        }


# ==================================================
# 3. LOCAL TESTING
# ==================================================

if __name__ == "__main__":

    print("SMARTENERGYAI FORWARD CHAINING ENGINE")
    print("=" * 70)

    # Illustrative rules for testing the engine
    rules = [

        Rule(

            rule_id="R01",

            name="Identify load-shifting opportunity",

            conditions=frozenset({

                "high_tariff_exists",

                "cheaper_period_exists"

            }),

            conclusions=frozenset({

                "load_shifting_opportunity"

            }),

            explanation=(
                "A cheaper electricity period is "
                "available compared with the high tariff."
            )

        ),

        Rule(

            rule_id="R02",

            name="Identify rescheduling candidate",

            conditions=frozenset({

                "load_shifting_opportunity",

                "flexible_appliance_available"

            }),

            conclusions=frozenset({

                "appliance_rescheduling_candidate"

            }),

            explanation=(
                "A flexible appliance may be "
                "suitable for load shifting."
            )

        ),

        Rule(

            rule_id="R03",

            name="Recommend appliance rescheduling",

            conditions=frozenset({

                "appliance_rescheduling_candidate",

                "feasible_alternative_schedule"

            }),

            conclusions=frozenset({

                "recommend_appliance_rescheduling"

            }),

            explanation=(
                "A feasible cheaper schedule exists "
                "for the flexible appliance."
            )

        )

    ]

    initial_facts = {

        "high_tariff_exists",

        "cheaper_period_exists",

        "flexible_appliance_available",

        "feasible_alternative_schedule"

    }

    engine = ForwardChainingEngine(rules)

    result = engine.infer(initial_facts)

    print("\nINITIAL FACTS")
    print("-" * 70)

    for fact in result["initial_facts"]:

        print("-", fact)

    print("\nINFERENCE TRACE")
    print("-" * 70)

    for step in result["inference_trace"]:

        print("\nIteration:", step["iteration"])

        print(
            "Rule:",
            step["rule_id"],
            "-",
            step["rule_name"]
        )

        print(
            "Conditions:",
            step["matched_conditions"]
        )

        print(
            "New facts:",
            step["inferred_facts"]
        )

        print(
            "Explanation:",
            step["explanation"]
        )

    print("\nFINAL INFERRED FACTS")
    print("-" * 70)

    for fact in result["inferred_facts"]:

        print("-", fact)

    print(
        "\nRules fired:",
        result["number_of_rules_fired"]
    )

    print(
        "Iterations:",
        result["iterations"]
    )

    print("\nForward Chaining completed successfully.")