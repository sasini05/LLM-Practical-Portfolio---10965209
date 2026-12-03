import re
import time
import math
import pyautogui
import pyperclip

from langchain_core.tools import tool
from lab06.tools.windows_utils import open_window, ensure_active


@tool
def calculator(expression: str) -> str:
    """Calculate a simple arithmetic expression using Windows
    Calculator, for example 25*4, 10+5, 20-8 or 100/4."""

    # Standardize mathematical operators
    expression = expression.replace("×", "*")
    expression = expression.replace("÷", "/")
    expression = expression.replace(" ", "")

    pattern = r"(\d+(?:\.\d+)?)([+\-*/])(\d+(?:\.\d+)?)"

    match = re.fullmatch(pattern, expression)

    if not match:
        return "Please provide a simple arithmetic expression."

    # Calculate the expected result for verification
    first, operator, second = match.groups()

    first = float(first)
    second = float(second)

    if operator == "+":
        expected = first + second

    elif operator == "-":
        expected = first - second

    elif operator == "*":
        expected = first * second

    else:
        if second == 0:
            return "Cannot divide by zero."

        expected = first / second

    # Open Windows Calculator
    open_window("calc.exe", "Calculator")

    # Ensure Calculator is ready
    time.sleep(2)
    ensure_active("Calculator")

    # Select Standard mode
    pyautogui.hotkey("alt", "1")
    time.sleep(1)

    previous_clipboard = pyperclip.paste()

    try:

        # Retry if the calculator returns an incorrect result
        for attempt in range(2):

            ensure_active("Calculator")

            # Clear previous calculations
            pyautogui.press("esc", presses=2, interval=0.3)
            time.sleep(1)

            # Enter the calculation slowly
            ensure_active("Calculator")
            pyautogui.write(expression, interval=0.4)

            time.sleep(0.5)
            pyautogui.press("enter")
            time.sleep(1)

            # Copy the displayed result
            ensure_active("Calculator")
            pyperclip.copy("")
            pyautogui.hotkey("ctrl", "c")
            time.sleep(0.5)

            result = pyperclip.paste().strip()

            # Verify the result
            try:
                actual = float(
                    result.replace(",", "").replace("−", "-")
                )

                if math.isclose(actual, expected, rel_tol=1e-10):
                    return f"{expression} = {result}"

            except ValueError:
                pass

            print("[RETRY] Calculator result could not be verified.")

    finally:
        pyperclip.copy(previous_clipboard)

    raise RuntimeError("Calculator result could not be verified.")