from rest_framework.exceptions import NotFound

from apps.common.exceptions import ServiceUnavailable


def call_household_service(
    function,
    *,
    unavailable_message=(
        "Household dataset is temporarily unavailable."
    ),
    **kwargs
):
    """Execute an energy service with API error handling."""

    try:

        return function(**kwargs)

    except FileNotFoundError as error:

        raise ServiceUnavailable(
            unavailable_message
        ) from error

    except ValueError as error:

        message = str(error)

        # Household and forecasting window errors.
        if message.startswith(
            "No valid forecasting window for "
        ) or (
            message.startswith("Household ")
            and "is not available" in message
        ):

            raise NotFound(
                "Household or forecast date is unavailable."
            ) from error

        # Tariff availability errors.
        if message.startswith(
            "Expected 48 tariff intervals"
        ):

            if "but found 0 " in message:

                raise NotFound(
                    "No tariff schedule is available "
                    "for the selected household and date."
                ) from error

            raise ServiceUnavailable(
                "A complete tariff schedule is "
                "temporarily unavailable."
            ) from error

        raise