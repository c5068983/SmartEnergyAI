from rest_framework import serializers

from apps.energy.models import EnergyHistory


class HistoryQuerySerializer(
    serializers.Serializer
):

    kind = serializers.ChoiceField(

        choices=[
            "forecast",
            "recommendation"
        ],

        required=False
    )

    limit = serializers.IntegerField(

        min_value=1,

        max_value=100,

        default=20
    )

    offset = serializers.IntegerField(

        min_value=0,

        default=0
    )


class EnergyHistoryListSerializer(
    serializers.ModelSerializer
):

    class Meta:

        model = EnergyHistory

        fields = [

            "id",

            "kind",

            "household_id",

            "forecast_date",

            "dataset_split",

            "model",

            "created_at"
        ]

        read_only_fields = fields


class EnergyHistoryDetailSerializer(
    EnergyHistoryListSerializer
):

    class Meta(
        EnergyHistoryListSerializer.Meta
    ):

        fields = (

            EnergyHistoryListSerializer.Meta.fields

            + [

                "parameters",

                "result"
            ]
        )

        read_only_fields = fields