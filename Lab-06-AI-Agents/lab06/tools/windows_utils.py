import subprocess
import time
import pygetwindow as gw


def is_target_window(window_title, app_name):

    title = (window_title or "").lower()
    app_name = app_name.lower()

    return (
        title == app_name
        or title.endswith(" - " + app_name)
    )


def ensure_active(app_name):

    active_title = gw.getActiveWindowTitle()

    if not is_target_window(active_title, app_name):
        raise RuntimeError(
            f"{app_name} is not the active window."
        )


def open_window(program, app_name):

    # Open the Windows application
    subprocess.Popen([program])

    # Allow the application time to open
    time.sleep(2)

    for attempt in range(10):

        # Check whether the correct application is active
        if is_target_window(
            gw.getActiveWindowTitle(), app_name
        ):
            return

        # Find the application window
        for window in gw.getAllWindows():

            if is_target_window(window.title, app_name):

                try:
                    if window.isMinimized:
                        window.restore()

                    window.activate()

                except Exception:
                    pass

        time.sleep(0.5)

    # Stop if the correct window could not be activated
    ensure_active(app_name)