from django.contrib.auth import get_user_model
from django.test import Client, TestCase
from django.urls import reverse


User = get_user_model()


class AuthenticationAPITests(TestCase):

    def setUp(self):

        self.client = Client(
            enforce_csrf_checks=True,
            HTTP_HOST="localhost",
        )

        self.password = "Cl0ud-Testing-99!"

        self.user = User.objects.create_user(
            username="existing_user",
            email="existing@example.com",
            password=self.password,
        )

        self.registration_data = {
            "username": "new_user",
            "email": "new@example.com",
            "first_name": "Test",
            "last_name": "User",
            "password": self.password,
        }

    def get_csrf_token(self):

        response = self.client.get(
            reverse("accounts:csrf")
        )

        self.assertEqual(response.status_code, 200)

        return response.json()["csrf_token"]

    def post_json(self, route, data, token):

        return self.client.post(
            reverse(route),
            data=data,
            content_type="application/json",
            HTTP_X_CSRFTOKEN=token,
        )

    # ==================================================
    # 1. CSRF PROTECTION
    # ==================================================

    def test_csrf_token_endpoint(self):

        token = self.get_csrf_token()

        self.assertTrue(token)

        self.assertIn(
            "csrftoken",
            self.client.cookies,
        )

    def test_registration_requires_csrf(self):

        response = self.client.post(
            reverse("accounts:register"),
            data=self.registration_data,
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 403)

    def test_login_requires_csrf(self):

        response = self.client.post(
            reverse("accounts:login"),
            data={
                "username": "existing_user",
                "password": self.password,
            },
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 403)

    # ==================================================
    # 2. REGISTRATION
    # ==================================================

    def test_successful_registration(self):

        response = self.post_json(
            "accounts:register",
            self.registration_data,
            self.get_csrf_token(),
        )

        self.assertEqual(response.status_code, 201)

        user = User.objects.get(
            username="new_user"
        )

        self.assertTrue(
            user.check_password(self.password)
        )

        self.assertFalse(user.is_staff)
        self.assertFalse(user.is_superuser)

        self.assertNotIn(
            "password",
            response.json()["user"],
        )

    def test_duplicate_username(self):

        data = {
            **self.registration_data,
            "username": "existing_user",
        }

        response = self.post_json(
            "accounts:register",
            data,
            self.get_csrf_token(),
        )

        self.assertEqual(response.status_code, 400)

    def test_weak_password(self):

        data = {
            **self.registration_data,
            "password": "123",
        }

        response = self.post_json(
            "accounts:register",
            data,
            self.get_csrf_token(),
        )

        self.assertEqual(response.status_code, 400)

        self.assertFalse(
            User.objects.filter(
                username="new_user"
            ).exists()
        )

    def test_registration_cannot_create_admin(self):

        data = {
            **self.registration_data,
            "is_staff": True,
            "is_superuser": True,
        }

        response = self.post_json(
            "accounts:register",
            data,
            self.get_csrf_token(),
        )

        self.assertEqual(response.status_code, 201)

        user = User.objects.get(
            username="new_user"
        )

        self.assertFalse(user.is_staff)
        self.assertFalse(user.is_superuser)

    # ==================================================
    # 3. LOGIN AND CURRENT USER
    # ==================================================

    def test_successful_login(self):

        response = self.post_json(
            "accounts:login",
            {
                "username": "existing_user",
                "password": self.password,
            },
            self.get_csrf_token(),
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["user"]["username"],
            "existing_user",
        )

        self.assertIn(
            "sessionid",
            self.client.cookies,
        )

    def test_invalid_credentials(self):

        response = self.post_json(
            "accounts:login",
            {
                "username": "existing_user",
                "password": "incorrect-password",
            },
            self.get_csrf_token(),
        )

        self.assertEqual(response.status_code, 401)

    def test_unauthenticated_current_user(self):

        response = self.client.get(
            reverse("accounts:current_user")
        )

        self.assertEqual(response.status_code, 401)

    def test_authenticated_current_user(self):

        self.client.force_login(self.user)

        response = self.client.get(
            reverse("accounts:current_user")
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["user"]["username"],
            "existing_user",
        )

    # ==================================================
    # 4. LOGOUT
    # ==================================================

    def test_successful_logout(self):

        login_response = self.post_json(
            "accounts:login",
            {
                "username": "existing_user",
                "password": self.password,
            },
            self.get_csrf_token(),
        )

        self.assertEqual(
            login_response.status_code,
            200,
        )

        new_token = login_response.json()["csrf_token"]

        response = self.post_json(
            "accounts:logout",
            {},
            new_token,
        )

        self.assertEqual(response.status_code, 200)

        response = self.client.get(
            reverse("accounts:current_user")
        )

        self.assertEqual(response.status_code, 401)

    def test_logout_requires_csrf(self):

        self.client.force_login(self.user)

        response = self.client.post(
            reverse("accounts:logout"),
            data={},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 403)