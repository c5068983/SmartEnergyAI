from apps.energy.models import EnergyHistory


def record_energy_history(
    user,
    kind,
    parameters,
    result
):
    """Store a server-generated AI result for its owner."""

    return EnergyHistory.objects.create(

        user=user,

        kind=kind,

        household_id=parameters["household_id"],

        forecast_date=parameters["forecast_date"],

        dataset_split=parameters["split"],

        model=parameters["model"],

        parameters=dict(parameters),

        result=result
    )