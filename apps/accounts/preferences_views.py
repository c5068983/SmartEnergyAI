from rest_framework.decorators import (
    api_view,
    permission_classes
)

from rest_framework.permissions import IsAuthenticated

from apps.accounts.models import UserPreference

from apps.accounts.preferences_serializers import (
    UserPreferenceSerializer
)

from apps.common.responses import success_response


@api_view(["GET", "PATCH"])
@permission_classes([IsAuthenticated])
def user_preferences(request):

    if request.method == "GET":

        preferences = UserPreference.objects.filter(
            user=request.user
        ).first()

        if preferences is None:

            preferences = UserPreference(
                user=request.user
            )

        serializer = UserPreferenceSerializer(
            preferences
        )

        return success_response(
            data=serializer.data
        )

    serializer = UserPreferenceSerializer(

        data=request.data,

        partial=True
    )

    serializer.is_valid(
        raise_exception=True
    )

    preferences, _ = (
        UserPreference.objects.update_or_create(

            user=request.user,

            defaults=serializer.validated_data
        )
    )

    return success_response(

        data=UserPreferenceSerializer(
            preferences
        ).data,

        message="Preferences updated successfully."
    )