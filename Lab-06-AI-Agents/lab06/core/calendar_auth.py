from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from lab06.config import (
    GOOGLE_CREDENTIALS_FILE,
    GOOGLE_TOKEN_FILE
)


SCOPES = [
    "https://www.googleapis.com/auth/calendar.events.owned"
]


def get_calendar_service():

    credentials = None

    # Load an existing authentication token
    if GOOGLE_TOKEN_FILE.exists():

        credentials = Credentials.from_authorized_user_file(
            str(GOOGLE_TOKEN_FILE),
            SCOPES
        )

    # Authenticate if no valid token exists
    if not credentials or not credentials.valid:

        # Refresh an expired token
        if (
            credentials
            and credentials.expired
            and credentials.refresh_token
        ):

            try:
                credentials.refresh(Request())

            except RefreshError:
                credentials = None

        # Open Google login if authentication is required
        if not credentials or not credentials.valid:

            if not GOOGLE_CREDENTIALS_FILE.exists():

                raise FileNotFoundError(
                    "Google credentials file was not found."
                )

            flow = InstalledAppFlow.from_client_secrets_file(
                str(GOOGLE_CREDENTIALS_FILE),
                SCOPES
            )

            credentials = flow.run_local_server(port=0)

        # Save the authentication token
        GOOGLE_TOKEN_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        GOOGLE_TOKEN_FILE.write_text(
            credentials.to_json(),
            encoding="utf-8"
        )

    # Connect to Google Calendar
    service = build(
        "calendar",
        "v3",
        credentials=credentials,
        cache_discovery=False
    )

    return service