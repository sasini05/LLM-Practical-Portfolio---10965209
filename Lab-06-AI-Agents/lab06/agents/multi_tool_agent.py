from lab06.core.agent_loop import run_agent

from lab06.tools.calculator_tool import calculator

from lab06.tools.system_tools import (
    get_date_time,
    open_notepad,
    search_files,
    create_text_file,
    get_system_info
)


def main():

    tools = [
        calculator,
        get_date_time,
        open_notepad,
        search_files,
        create_text_file,
        get_system_info
    ]

    run_agent(tools, "MULTI-TOOL AI AGENT")


if __name__ == "__main__":
    main()