from lab06.core.agent_loop import run_agent
from lab06.tools.calculator_tool import calculator


def main():

    tools = [
        calculator
    ]

    run_agent(tools, "CALCULATOR AI AGENT")


if __name__ == "__main__":
    main()