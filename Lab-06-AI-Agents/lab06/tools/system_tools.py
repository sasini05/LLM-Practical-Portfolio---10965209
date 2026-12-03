from datetime import datetime
from pathlib import Path

import platform
import time
import psutil
import pyautogui
import pygetwindow as gw
import pyperclip

from langchain_core.tools import tool

from lab06.config import PROJECT_ROOT, TEST_FILES_DIR
from lab06.tools.windows_utils import open_window, ensure_active

""" Tool 1 – Date and Time
retrieves the actual date and time from computer instead of relying on the LLM's training knowledge.
"""

@tool
def get_date_time() -> str:
    """Get the current local date and time."""

    current_time = datetime.now().astimezone()

    return current_time.strftime(
        "%A, %d %B %Y, %I:%M:%S %p"
    )

""" Tool 2 – Notepad
retrieves the content of the Notepad application.
"""
@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the provided text."""

    # Open Notepad
    open_window("notepad.exe", "Notepad")

    # Create a new document
    pyautogui.hotkey("ctrl", "n")
    time.sleep(1)

    ensure_active("Notepad")

    # Check that a new untitled document is open
    title = gw.getActiveWindowTitle() or ""

    if "untitled" not in title.lower():
        return "Could not confirm that a new document is open."

    # Paste the requested text
    previous_clipboard = pyperclip.paste()

    try:
        pyperclip.copy(text)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(0.5)

    finally:
        pyperclip.copy(previous_clipboard)

    return f"Opened Notepad and entered: {text}"

""" Tool 3 – File search
search for files by name or extension, including files inside subdirectories. It reports the total number of matches and displays up to 30 paths to avoid 
overwhelming the user with too many results.
"""
@tool
def search_files(directory: str, pattern: str) -> str:
    """Search a directory and its subdirectories for files.
    Use patterns such as *.pdf, *.txt or test.txt."""

    folder = Path(directory).expanduser()

    # Resolve relative paths against the project root
    if not folder.is_absolute():
        folder = PROJECT_ROOT / folder

    # Check whether the directory exists
    if not folder.is_dir():
        return f"Directory not found: {folder}"

    # Convert an extension such as .pdf into *.pdf
    if pattern.startswith("."):
        pattern = "*" + pattern

    # Search for matching files
    files = sorted(
        file for file in folder.rglob(pattern)
        if file.is_file()
    )

    if not files:
        return "No matching files found."

    # Display the matching files
    result = "\n".join(
        str(file) for file in files[:30]
    )

    return (
        f"Found {len(files)} matching files. "
        f"Showing up to 30 results:\n{result}"
    )

""" Tool 4 – File creation"""
@tool
def create_text_file(filename: str, content: str) -> str:
    """Create a text file in the project's outputs/test_files
    folder using a filename and text content."""

    # Only allow a filename, not an external path
    if Path(filename).name != filename:
        return "Please provide a filename only."

    if not filename.lower().endswith(".txt"):
        return "Please provide a .txt filename."

    # Ensure that the output folder exists
    TEST_FILES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Create the file path
    file_path = TEST_FILES_DIR / filename

    try:
        # Create the file without overwriting existing files
        with file_path.open("x", encoding="utf-8") as file:
            file.write(content)

    except FileExistsError:
        return f"File already exists: {file_path}"

    return f"File created successfully: {file_path}"


""" Tool 5 – System information
This tool uses Python's platform library and psutil to obtain the actual computer specifications.
"""
@tool
def get_system_info() -> str:
    """Retrieve the computer's operating system,
    processor, CPU cores and total RAM."""

    ram_gb = psutil.virtual_memory().total / (1024 ** 3)

    information = f"""
Operating System: {platform.system()}
OS Version: {platform.release()}
Processor: {platform.processor()}
Architecture: {platform.machine()}
Physical CPU Cores: {psutil.cpu_count(logical=False)}
Logical CPU Cores: {psutil.cpu_count(logical=True)}
Total RAM: {ram_gb:.2f} GB
"""

    return information.strip()