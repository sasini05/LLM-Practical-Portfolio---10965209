from datetime import datetime, timedelta, time
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

from lab06.config import CALENDAR_TIMEZONE
from lab06.core.calendar_auth import get_calendar_service


LOCAL_TZ = ZoneInfo(CALENDAR_TIMEZONE)


def parse_local_datetime(value):

    text = value.strip()

    # Ensure that both a date and time are provided
    if "T" not in text and " " not in text:
        raise ValueError("Both date and time are required.")

    date_time = datetime.fromisoformat(text)

    # Assign Sri Lankan timezone if none was provided
    if date_time.tzinfo is None:

        date_time = date_time.replace(
            tzinfo=LOCAL_TZ
        )

    return date_time.astimezone(LOCAL_TZ)


def format_event_time(event, field):

    event_time = event.get(field, {})

    if event_time.get("dateTime"):

        date_time = datetime.fromisoformat(
            event_time["dateTime"]
        )

        if date_time.tzinfo is None:

            date_time = date_time.replace(
                tzinfo=ZoneInfo(
                    event_time.get("timeZone", CALENDAR_TIMEZONE)
                )
            )

        return date_time.astimezone(LOCAL_TZ).strftime(
            "%d %b %Y, %I:%M %p"
        )

    return event_time.get("date", "Unknown")

@tool
def get_today_schedule() -> str:
    """Retrieve today's events from the user's primary Google
    Calendar using the Asia/Colombo timezone."""

    service = get_calendar_service()

    today = datetime.now(LOCAL_TZ).date()

    # Beginning of today
    start_of_day = datetime.combine(
        today,
        time.min,
        tzinfo=LOCAL_TZ
    )

    # Beginning of tomorrow
    end_of_day = start_of_day + timedelta(days=1)

    events = []
    page_token = None

    # Retrieve every page of calendar events
    while True:

        result = service.events().list(
            calendarId="primary",
            timeMin=start_of_day.isoformat(),
            timeMax=end_of_day.isoformat(),
            timeZone=CALENDAR_TIMEZONE,
            singleEvents=True,
            orderBy="startTime",
            pageToken=page_token
        ).execute()

        events.extend(result.get("items", []))

        page_token = result.get("nextPageToken")

        if not page_token:
            break

    if not events:

        return (
            f"No events scheduled for {today} "
            "on your primary calendar."
        )

    schedule = [
        f"Today's schedule ({today}):"
    ]

    for i, event in enumerate(events, start=1):

        title = event.get("summary", "Untitled event")

        # Handle all-day calendar events
        if "date" in event.get("start", {}):

            schedule.append(
                f"{i}. {title} — All-day event"
            )

        else:

            start = format_event_time(event, "start")
            end = format_event_time(event, "end")

            schedule.append(
                f"{i}. {title}\n"
                f"   Start: {start}\n"
                f"   End: {end}"
            )

    return "\n".join(schedule)

#Tool 2 – Create a calendar event
@tool
def create_calendar_event(
    title: str,
    start_time: str,
    end_time: str,
    description: str = ""
) -> str:
    """Create a calendar event after user approval.

    Provide a title, start_time and end_time.
    Use the format YYYY-MM-DD HH:MM in Asia/Colombo time.
    The description is optional.
    """

    if not title.strip():
        return "Please provide an event title."

    # Validate the date and time
    try:

        start = parse_local_datetime(start_time)
        end = parse_local_datetime(end_time)

    except ValueError:

        return (
            "Invalid date or time. "
            "Use the format YYYY-MM-DD HH:MM."
        )

    # Ensure the end time is after the start time
    if end <= start:

        return "The end time must be after the start time."

    # Display the event details before creation
    print("\n" + "=" * 45)
    print("CALENDAR EVENT PREVIEW")
    print("=" * 45)

    print("Title:", title)
    print("Start:", start.strftime("%d %b %Y, %I:%M %p"))
    print("End:", end.strftime("%d %b %Y, %I:%M %p"))
    print("Timezone:", CALENDAR_TIMEZONE)
    print("Description:", description)

    # Obtain direct user approval
    approval = input(
        "\nCreate this event? Type yes to confirm: "
    ).strip().lower()

    if approval != "yes":

        return "Event creation cancelled. No event was created."

    # Connect to Google Calendar
    service = get_calendar_service()

    # Prepare the event data
    event = {
        "summary": title,
        "description": description,
        "start": {
            "dateTime": start.isoformat(),
            "timeZone": CALENDAR_TIMEZONE
        },
        "end": {
            "dateTime": end.isoformat(),
            "timeZone": CALENDAR_TIMEZONE
        }
    }

    # Create the event
    created_event = service.events().insert(
        calendarId="primary",
        body=event,
        sendUpdates="none"
    ).execute()

    return (
        f"Event created successfully: "
        f"{created_event.get('summary', title)}\n"
        f"Start: {start.strftime('%d %b %Y, %I:%M %p')}\n"
        f"End: {end.strftime('%d %b %Y, %I:%M %p')}\n"
        f"Event link: {created_event.get('htmlLink', 'Unavailable')}"
    )