import json
from copy import deepcopy
from unittest.mock import Mock

import pytest

from services import recommendation_service as service
from reasoning import facts


# ==================================================
# 1. SYNTHETIC RECOMMENDATION FIXTURES
# ==================================================

@pytest.fixture
def mock_services(monkeypatch):

    monkeypatch.setattr(
        facts,
        "get_consumption_threshold",
        lambda: 0.35
    )

    def mock_cost(
        household_id,
        forecast_date,
        model="cnn",
        split="test"
    ):

        intervals = []

        for index in range(48):

            high_tariff = index in (10, 11)

            consumption = (
                0.20 if high_tariff else 0.10
            )

            price = (
                0.672 if high_tariff else 0.1176
            )

            intervals.append({

                "interval": index,

                "time": (
                    f"{index // 2:02d}:"
                    f"{index % 2 * 30:02d}"
                ),

                "consumption_kwh": consumption,

                "price_gbp_per_kwh": price,

                "tariff_level": (
                    "high" if high_tariff else "normal"
                ),

                "cost_gbp": consumption * price

            })

        return {

            "household_id": household_id,

            "forecast_date": forecast_date,

            "dataset_split": split,

            "tariff_type": "ToU",

            "cost_estimates": {
                model: {
                    "intervals": intervals,
                    "summary": {
                        "total_cost_gbp": sum(
                            item["cost_gbp"]
                            for item in intervals
                        )
                    }
                }
            }

        }

    def mock_classification(
        household_id,
        forecast_date,
        split="test"
    ):

        categories = ["MEDIUM"] * 48

        categories[10] = "HIGH"

        categories[11] = "LOW"

        categories[12] = "HIGH"

        return {

            "household_id": household_id,

            "forecast_date": forecast_date,

            "dataset_split": split,

            "class_thresholds": {
                "lower_threshold_kwh": 0.062,
                "upper_threshold_kwh": 0.142
            },

            "class_distribution": {
                category: categories.count(category)
                for category in [
                    "LOW", "MEDIUM", "HIGH"
                ]
            },

            "summary": {
                "average_predicted_class_probability": 0.80
            },

            "intervals": [
                {
                    "interval": index,
                    "time": (
                        f"{index // 2:02d}:"
                        f"{index % 2 * 30:02d}"
                    ),
                    "category": category,
                    "confidence": 0.80
                }
                for index, category in enumerate(
                    categories
                )
            ]

        }

    schedule = {

        "appliance_name": "Washing Machine",

        "original_schedule": {
            "start_time": "05:00",
            "end_time": "06:00",
            "start_interval": 10,
            "end_interval": 12,
            "cost_gbp": 0.672
        },

        "optimised_schedule": {
            "start_time": "04:00",
            "end_time": "05:00",
            "start_interval": 8,
            "end_interval": 10,
            "cost_gbp": 0.1176
        },

        "potential_saving_gbp": 0.5544,

        "feasible_alternative_schedule": True

    }

    cost_mock = Mock(side_effect=mock_cost)

    classification_mock = Mock(
        side_effect=mock_classification
    )

    appliance_mock = Mock(
        return_value=schedule
    )

    monkeypatch.setattr(
        service,
        "estimate_household_cost",
        cost_mock
    )

    monkeypatch.setattr(
        service,
        "classify_household",
        classification_mock
    )

    monkeypatch.setattr(
        service,
        "optimise_appliance_schedule",
        appliance_mock
    )

    return {
        "cost": cost_mock,
        "classification": classification_mock,
        "appliance": appliance_mock
    }


@pytest.fixture
def appliance():

    return {

        "appliance_name": "Washing Machine",

        "energy_kwh": 1.0,

        "duration_intervals": 2,

        "original_start": 10,

        "earliest_start": 0,

        "latest_finish": 48

    }


def recommend(**overrides):

    parameters = {
        "household_id": "TEST001",
        "forecast_date": "2013-11-14",
        "model": "random_forest",
        "split": "test"
    }

    parameters.update(overrides)

    return service.generate_recommendations(
        **parameters
    )


def recommendation_facts(result):

    return {
        item["fact"]
        for item in result["recommendations"]
    }


# ==================================================
# 2. RECOMMENDATION RESPONSE VALIDATION
# ==================================================

def test_recommendation_response_metadata(
    mock_services
):

    result = recommend()

    assert result["status"] == "success"

    assert result["household_id"] == "TEST001"

    assert result["forecast_date"] == "2013-11-14"

    assert result["dataset_split"] == "test"

    assert result["model"] == "random_forest"

    assert result["tariff_type"] == "ToU"

    assert result["currency"] == "GBP"

    assert result["includes_standing_charge"] is False

    assert result["classification_enabled"] is True


def test_recommendation_numerical_evidence(
    mock_services
):

    result = recommend()

    assert result[
        "predicted_daily_consumption_kwh"
    ] == pytest.approx(5.0)

    assert result[
        "predicted_daily_cost_gbp"
    ] == pytest.approx(0.80976)


def test_recommendation_count(mock_services):

    result = recommend()

    assert result["number_of_recommendations"] == (
        len(result["recommendations"])
    )

    assert result["number_of_recommendations"] > 0


def test_recommendation_structure(mock_services):

    result = recommend()

    required_fields = {
        "fact",
        "category",
        "severity",
        "title",
        "message"
    }

    for recommendation in result["recommendations"]:

        assert required_fields.issubset(
            recommendation
        )

        assert recommendation["title"]

        assert recommendation["message"]

        assert recommendation["severity"] in {
            "warning", "success", "info"
        }


def test_no_duplicate_recommendations(
    mock_services
):

    result = recommend()

    identifiers = [
        item["fact"]
        for item in result["recommendations"]
    ]

    assert len(identifiers) == len(set(identifiers))


# ==================================================
# 3. FORECAST MODEL AND DATASET SELECTION
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["cnn", "random_forest", "baseline"]
)
def test_forecasting_model_selection(
    mock_services,
    model
):

    result = recommend(model=model)

    assert result["model"] == model

    mock_services["cost"].assert_called_once_with(
        "TEST001",
        "2013-11-14",
        model=model,
        split="test"
    )

    assert result["evidence"]["classification"][
        "forecasting_model"
    ] == model


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"]
)
def test_recommendation_dataset_selection(
    mock_services,
    split
):

    result = recommend(split=split)

    assert result["dataset_split"] == split

    mock_services["cost"].assert_called_once_with(
        "TEST001",
        "2013-11-14",
        model="random_forest",
        split=split
    )

    mock_services[
        "classification"
    ].assert_called_once_with(
        household_id="TEST001",
        forecast_date="2013-11-14",
        split=split
    )


# ==================================================
# 4. BUDGET RECOMMENDATIONS
# ==================================================

def test_budget_exceeded(mock_services):

    result = recommend(
        daily_budget_gbp=0.50
    )

    identifiers = recommendation_facts(result)

    assert "budget_warning" in identifiers

    assert "prioritise_cost_reduction" in identifiers

    assert "budget_status_acceptable" not in identifiers


def test_budget_within_limit(mock_services):

    result = recommend(
        daily_budget_gbp=2.0
    )

    identifiers = recommendation_facts(result)

    assert "budget_status_acceptable" in identifiers

    assert "budget_warning" not in identifiers


def test_no_budget_recommendation(mock_services):

    result = recommend()

    identifiers = recommendation_facts(result)

    assert "budget_warning" not in identifiers

    assert "budget_status_acceptable" not in identifiers

    assert result["daily_budget_gbp"] is None


# ==================================================
# 5. CLASSIFICATION RECOMMENDATIONS
# ==================================================

@pytest.mark.parametrize(
    "fact,rule_id,expected_times",
    [
        (
            "relative_consumption_warning",
            "R16",
            ["05:00", "06:00"]
        ),
        (
            "classification_based_cost_risk",
            "R17",
            ["05:00"]
        ),
        (
            "predicted_low_usage_during_high_tariff",
            "R18",
            ["05:30"]
        ),
        (
            "multi_model_high_consumption_agreement",
            "R19",
            ["05:00"]
        ),
        (
            "multi_model_prediction_uncertainty",
            "R20",
            ["05:30", "06:00"]
        )
    ]
)
def test_classification_recommendations(
    mock_services,
    fact,
    rule_id,
    expected_times
):

    result = recommend()

    assert rule_id in (
        result["reasoning"]["rules_fired"]
    )

    recommendation = next(
        item
        for item in result["recommendations"]
        if item["fact"] == fact
    )

    assert recommendation[
        "affected_times_gmt"
    ] == expected_times


def test_classification_agreement_evidence(
    mock_services
):

    result = recommend()

    evidence = result["evidence"]["classification"]

    assert evidence["classification_high_intervals"] == 2

    assert evidence["high_agreement_intervals"] == 1

    assert evidence["high_disagreement_intervals"] == 2

    assert evidence["total_agreement_intervals"] == 46

    assert evidence["total_disagreement_intervals"] == 2

    assert evidence["model_agreement_percent"] == (
        pytest.approx(46 / 48 * 100)
    )


def test_model_agreement_is_not_accuracy(
    mock_services
):

    result = recommend()

    recommendation = next(
        item
        for item in result["recommendations"]
        if item["fact"] == (
            "multi_model_prediction_uncertainty"
        )
    )

    assert "not a measured accuracy" in (
        recommendation["message"]
    )


def test_classification_disabled(mock_services):

    result = recommend(
        include_classification=False
    )

    assert result["classification_enabled"] is False

    assert result["classification"] is None

    assert "classification" not in result["evidence"]

    assert not (
        service.CLASSIFICATION_RECOMMENDATION_FACTS
        & recommendation_facts(result)
    )

    mock_services[
        "classification"
    ].assert_not_called()

    assert "high_price_warning" in (
        recommendation_facts(result)
    )


def test_relative_high_is_not_extreme_consumption(
    mock_services
):

    result = recommend()

    identifiers = recommendation_facts(result)

    assert "relative_consumption_warning" in identifiers

    assert "consumption_warning" not in identifiers

    assert "high_cost_risk" not in identifiers


# ==================================================
# 6. APPLIANCE RECOMMENDATIONS
# ==================================================

def test_successful_appliance_recommendation(
    mock_services,
    appliance
):

    result = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    assert "R07" in result["reasoning"]["rules_fired"]

    assert "recommend_appliance_rescheduling" in (
        recommendation_facts(result)
    )

    assert result["appliance_schedule"][
        "potential_saving_gbp"
    ] == pytest.approx(0.5544)

    mock_services["appliance"].assert_called_once_with(
        household_id="TEST001",
        forecast_date="2013-11-14",
        split="test",
        **appliance
    )


def test_appliance_recommendation_message(
    mock_services,
    appliance
):

    result = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    recommendation = next(
        item
        for item in result["recommendations"]
        if item["fact"] == (
            "recommend_appliance_rescheduling"
        )
    )

    assert recommendation["severity"] == "success"

    assert "05:00" in recommendation["message"]

    assert "04:00" in recommendation["message"]

    assert "£0.5544" in recommendation["message"]


def test_restricted_appliance_schedule(
    mock_services,
    appliance
):

    schedule = mock_services[
        "appliance"
    ].return_value

    schedule["feasible_alternative_schedule"] = False

    schedule["potential_saving_gbp"] = 0.0

    schedule["optimised_schedule"] = deepcopy(
        schedule["original_schedule"]
    )

    appliance["earliest_start"] = 10

    appliance["latest_finish"] = 12

    result = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    identifiers = recommendation_facts(result)

    assert "R07" not in result["reasoning"]["rules_fired"]

    assert "recommend_appliance_rescheduling" not in (
        identifiers
    )

    assert "no_cheaper_appliance_schedule" in identifiers


def test_appliance_details_required(mock_services):

    result = recommend(
        flexible_appliance_available=True
    )

    assert "assess_appliance_schedule" in (
        recommendation_facts(result)
    )

    assert result["appliance_schedule"] is None

    mock_services["appliance"].assert_not_called()


def test_no_flexible_appliance(mock_services):

    result = recommend()

    identifiers = recommendation_facts(result)

    assert "assess_appliance_schedule" not in identifiers

    assert "recommend_appliance_rescheduling" not in (
        identifiers
    )

    mock_services["appliance"].assert_not_called()


def test_no_duplicate_schedule_assessment(
    mock_services,
    appliance
):

    result = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    assert "assess_appliance_schedule" not in (
        recommendation_facts(result)
    )


def test_appliance_savings_not_subtracted_from_forecast(
    mock_services,
    appliance
):

    original = recommend()

    updated = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    assert updated["predicted_daily_cost_gbp"] == (
        original["predicted_daily_cost_gbp"]
    )

    assert updated["predicted_daily_consumption_kwh"] == (
        original["predicted_daily_consumption_kwh"]
    )


# ==================================================
# 7. INVALID INPUT VALIDATION
# ==================================================

@pytest.mark.parametrize(
    "model",
    ["unknown", "both", "gradient_boosting", ""]
)
def test_invalid_recommendation_model(
    mock_services,
    model
):

    with pytest.raises(ValueError):

        recommend(model=model)

    mock_services["cost"].assert_not_called()


@pytest.mark.parametrize(
    "value",
    ["yes", 1, None]
)
def test_invalid_classification_flag(
    mock_services,
    value
):

    with pytest.raises(ValueError):

        recommend(include_classification=value)


@pytest.mark.parametrize(
    "value",
    ["yes", 1, None]
)
def test_invalid_flexible_appliance_flag(
    mock_services,
    value
):

    with pytest.raises(ValueError):

        recommend(
            flexible_appliance_available=value
        )


@pytest.mark.parametrize(
    "budget",
    [-1, float("nan"), float("inf")]
)
def test_invalid_daily_budget(
    mock_services,
    budget
):

    with pytest.raises(ValueError):

        recommend(daily_budget_gbp=budget)


def test_appliance_without_flexibility_confirmation(
    mock_services,
    appliance
):

    with pytest.raises(ValueError):

        recommend(
            flexible_appliance_available=False,
            appliance=appliance
        )

    mock_services["appliance"].assert_not_called()


def test_invalid_appliance_object(mock_services):

    with pytest.raises(ValueError):

        recommend(
            flexible_appliance_available=True,
            appliance="Washing Machine"
        )


def test_missing_appliance_parameters(
    mock_services,
    appliance
):

    del appliance["energy_kwh"]

    with pytest.raises(ValueError):

        recommend(
            flexible_appliance_available=True,
            appliance=appliance
        )


def test_unsupported_appliance_parameters(
    mock_services,
    appliance
):

    appliance["unknown_parameter"] = True

    with pytest.raises(ValueError):

        recommend(
            flexible_appliance_available=True,
            appliance=appliance
        )


# ==================================================
# 8. RECOMMENDATION PRIORITY AND RULE TRACE
# ==================================================

def test_recommendation_severity_order(
    mock_services,
    appliance
):

    result = recommend(
        daily_budget_gbp=0.50,
        flexible_appliance_available=True,
        appliance=appliance
    )

    priority = {
        "warning": 0,
        "success": 1,
        "info": 2
    }

    actual_order = [
        priority[item["severity"]]
        for item in result["recommendations"]
    ]

    assert actual_order == sorted(actual_order)


def test_recommendations_supported_by_inference(
    mock_services,
    appliance
):

    result = recommend(
        daily_budget_gbp=0.50,
        flexible_appliance_available=True,
        appliance=appliance
    )

    inferred = set(
        result["reasoning"]["inferred_facts"]
    )

    assert recommendation_facts(
        result
    ).issubset(inferred)


def test_multistage_reasoning_trace(
    mock_services,
    appliance
):

    result = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    trace = {
        item["rule_id"]: item["iteration"]
        for item in result["reasoning"]["inference_trace"]
    }

    assert (
        trace["R04"]
        < trace["R05"]
        < trace["R06"]
        < trace["R07"]
    )

    assert trace["R16"] < trace["R17"]

    assert trace["R16"] < trace["R19"]


def test_empty_inference_produces_no_recommendations():

    result = service.build_recommendations(
        {"inferred_facts": []},
        evidence={}
    )

    assert result == []


def test_unrelated_inference_ignored():

    result = service.build_recommendations(
        {
            "inferred_facts": [
                "unrelated_test_fact"
            ]
        },
        evidence={}
    )

    assert result == []


# ==================================================
# 9. REPRODUCIBILITY AND JSON COMPATIBILITY
# ==================================================

def test_recommendations_are_deterministic(
    mock_services
):

    first = recommend()

    second = recommend()

    assert first == second


def test_appliance_input_not_modified(
    mock_services,
    appliance
):

    original = deepcopy(appliance)

    recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    assert appliance == original


def test_recommendation_json_compatibility(
    mock_services,
    appliance
):

    result = recommend(
        daily_budget_gbp=0.50,
        flexible_appliance_available=True,
        appliance=appliance
    )

    serialised = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialised) == result


def test_print_recommendations(
    mock_services,
    appliance,
    capsys
):

    result = recommend(
        flexible_appliance_available=True,
        appliance=appliance
    )

    service.print_recommendations(result)

    output = capsys.readouterr().out

    assert "HOUSEHOLD ENERGY RECOMMENDATIONS" in output

    assert "CLASSIFICATION AND MODEL AGREEMENT" in output

    assert "REASONING SUMMARY" in output

    assert "APPLIANCE OPTIMISATION" in output