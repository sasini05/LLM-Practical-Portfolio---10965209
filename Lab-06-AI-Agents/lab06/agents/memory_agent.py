from langchain_core.messages import HumanMessage, AIMessage

from lab06.core.llm import get_llm
from lab06.core.agent_loop import ask_agent

from lab06.tools.calculator_tool import calculator

from lab06.tools.memory_tool import (
    initialize_memory,
    remember_information,
    search_memory
)


MEMORY_PROMPT = """
You are a helpful AI assistant with memory.

Always use the calculator tool for mathematical calculations.

When the user asks about their previously saved name,
course, university or interests, use the search_memory tool.

Use the information returned by the memory tool
to answer the user's question.

Use recent conversation history to understand
the context of the conversation.

If information is unavailable, say that you do not know.
Do not invent personal information.

Acknowledge new information provided by the user.
The program separately handles permanent memory storage.

Do not repeat a tool call if its result is already available.
"""


def main():

    # Initialize the SQLite database
    initialize_memory()

    # Register the two available tools
    tools = [
        calculator,
        search_memory
    ]

    # Initialize the LLM
    llm = get_llm()
    model = llm.bind_tools(tools)

    tools_by_name = {
        tool.name: tool for tool in tools
    }

    # Short-term conversation memory
    history = []

    print("=" * 50)
    print("INTELLIGENT AI AGENT WITH MEMORY")
    print("Short-term conversation memory")
    print("Long-term SQLite memory")
    print("Type 'exit' to stop the agent.")
    print("=" * 50)

    while True:

        query = input("\nYou: ").strip()

        if query.lower() == "exit":
            print("Agent stopped. SQLite memory retained.")
            break

        if not query:
            continue

        try:

            # Detect and save useful information
            saved_memory = remember_information(query)

            if saved_memory:
                print("[MEMORY SAVED]", saved_memory)

            else:
                print("[MEMORY] No new information to save.")

            # Generate the agent response
            answer = ask_agent(
                query,
                model,
                tools_by_name,
                history=history,
                system_prompt=MEMORY_PROMPT
            )

            print("\nAgent:", answer)

            # Update short-term conversation history
            history.append(
                HumanMessage(content=query)
            )

            history.append(
                AIMessage(content=answer)
            )

            # Retain the last five conversation turns
            history = history[-10:]

            print("[SHORT-TERM MEMORY] Conversation updated.")

        except Exception as error:
            print("Error:", error)


if __name__ == "__main__":
    main()