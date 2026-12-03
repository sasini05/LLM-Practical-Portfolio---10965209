# Lab 06 – Building a Tool-Using AI Agent with Ollama

**Module:** PUSL 3205 – Large Language Models and Generative AI  
**Environment:** Python, Windows, VS Code and PowerShell  
**Status:** Parts A–D developed; Part E partially completed; final integrated exercise pending.

## Overview

This practical explores how a locally hosted large language model can be extended into a tool-using AI agent. The project progressively introduces calculator and Windows automation tools, conversational memory, persistent SQLite memory, Retrieval-Augmented Generation (RAG), Google Calendar integration and visual workflow automation using n8n.

The university RAG knowledge base developed in Lab 05 is reused in Part C. The implementation is organised into a modular Python package to separate agent logic, tools, configuration and document retrieval.

## Objectives

- Develop an AI agent using a local Ollama model and LangChain.
- Register and execute tools based on natural-language requests.
- Implement short-term and persistent long-term memory.
- Integrate document-grounded university question answering.
- Connect AI agents to Google Calendar using OAuth.
- Explore low-code AI workflow automation with Docker and n8n.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Agent and tool implementation |
| Ollama – `llama3.2:3b` | Local language model |
| LangChain and LangChain Ollama | Model integration and tool calling |
| PyAutoGUI and PyGetWindow | Windows desktop automation |
| psutil | Computer system information |
| SQLite | Persistent user memory |
| `qwen3-embedding:0.6b` | Document and query embeddings |
| ChromaDB and hybrid retrieval | University knowledge-base retrieval |
| Google Calendar API and OAuth 2.0 | Calendar integration |
| Docker Desktop and n8n | Visual workflow automation |
| VS Code and Jupyter Notebook | Development, testing and documentation |

## Project Structure

```text
Lab-06-AI-Agents/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Lab_Sheet_06.ipynb
├── lab06/
│   ├── config.py
│   ├── agents/
│   │   ├── calculator_agent.py
│   │   ├── multi_tool_agent.py
│   │   ├── memory_agent.py
│   │   ├── rag_agent.py
│   │   └── calendar_agent.py
│   ├── core/
│   ├── tools/
│   └── rag/
├── data/
│   ├── knowledge_base/
│   ├── vector_store/
│   └── memory/
├── credentials/
├── n8n/
│   └── workflows/
└── outputs/
    ├── test_files/
    └── screenshots/
```

The folder structure separates executable modules, input data, generated storage, local credentials, workflow exports and practical evidence. Private credentials and generated databases are kept locally. Workflow exports are included when available.

## Setup and Execution

Run the following from the `Lab-06-AI-Agents` folder.

```powershell
python --version
python -m pip install -r requirements.txt
ollama list
```

Python 3.12 is recommended. Activate the existing virtual environment before installing dependencies and executing the Python modules. Use the same environment as the Jupyter notebook kernel.

If the required Ollama models are not already installed:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Ollama must be running before executing the AI agents.

## Part A – Building a Calculator Agent

The first stage implements a tool-using AI agent that accepts user requests, selects a registered tool and returns a response based on the tool result.

The agent is then extended with multiple utilities.

| Tool | Function |
|---|---|
| Calculator | Perform mathematical calculations |
| Date and Time | Retrieve the current local date and time |
| Notepad | Open Notepad and write supplied text |
| File Search | Search for files in a specified directory |
| File Creation | Create a text file with supplied content |
| System Information | Retrieve computer specifications |

Run the calculator and multi-tool agents:

```powershell
python -m lab06.agents.calculator_agent
python -m lab06.agents.multi_tool_agent
```

Example test prompts:

- Calculate 25 × 4.
- What is the date today?
- Open Notepad and write Hello Students.
- Find all PDF files in a specified folder.
- Create a file called test.txt with Hello World.
- Show my computer specifications.

The file creation tool is restricted to `outputs/test_files/`. An early calculator test returned an incorrect value, highlighting the need to verify tool results independently of the language model.

## Part B – Give the AI Agent Memory

This part adds short-term conversation memory and long-term SQLite memory to the agent.

- **Short-term memory:** Maintains context during the current conversation.
- **Long-term memory:** Stores useful user information in a local SQLite database for later retrieval.
- **Memory search tool:** Retrieves previously stored information in response to user questions.

```powershell
python -m lab06.agents.memory_agent
```

Example interaction (expected behaviour):

```text
User: My name is Alex.
User: What is my name?
Agent: Your name is Alex.
```

During development, a name-save message was observed. History-handling errors and malformed model-generated search calls were identified and addressed in the agent logic. Recall and persistence should be verified using the recorded test results.

## Part C – RAG-Powered AI Agent

The agent is extended with a university knowledge-search tool, reusing the RAG approach from Lab 05.

The workflow loads university documents, splits them into chunks, generates embeddings, stores the embeddings in ChromaDB and retrieves relevant passages to support grounded responses. The RAG agent combines calculator, memory search and knowledge search tools.

Place the university PDFs in `data/knowledge_base/` and synchronise the index:

```powershell
python -c "from lab06.rag.ingest import sync_data_folder; print(sync_data_folder())"
python -c "from lab06.rag.ingest import collection_count, indexed_documents; print(collection_count()); print(indexed_documents())"
```

Verified indexing result:

```text
Indexed chunks: 39
Indexed documents: {'COMPUTING_AWARD_HANDBOOK_MOHE__2_.pdf': 39}
```

A subsequent synchronisation skipped the two existing PDF filenames and reported no failed files.

Run the RAG agent:

```powershell
python -m lab06.agents.rag_agent
```

The agent is instructed to answer university questions using the retrieved context and identify document/page sources where available. Successful indexing does not by itself establish answer correctness.

## Part D – Google Calendar Integration

The Python agent is extended with Google Calendar tools to retrieve today's schedule and create calendar events using the Google Calendar API.

The setup uses an OAuth desktop application credential, the authorised primary calendar and the `Asia/Colombo` timezone.

The local credential is stored at:

```text
credentials/google_credentials.json
```

Run the calendar-enabled agent:

```powershell
python -m lab06.agents.calendar_agent
```

Example test prompts:

- What events do I have today?
- Create a study session tomorrow from 2 PM to 3 PM.

Calendar retrieval and creation results must be verified against the actual authorised calendar. OAuth credentials and tokens must not be included in the GitHub repository.

## Part E – Workflow Automation with n8n

**Status: Partially completed.**

n8n was deployed locally using Docker. A basic workflow was successfully created and executed, followed by the initial configuration of a local AI Agent workflow.

### Basic workflow

```mermaid
flowchart LR
    A[Manual Trigger] --> B[Edit Fields]
```

The Edit Fields node produced one successful output item:

```json
[
  {
    "lab": "Lab 06 - AI Agents",
    "message": "Hello from n8n",
    "status": "Workflow executed successfully"
  }
]
```

### AI Agent workflow

```mermaid
flowchart LR
    C[Chat Trigger] --> A[AI Agent]
    O[Ollama Chat Model] -.-> A
    M[Simple Memory] -.-> A
    G[Google Calendar – Get Many Events] -.-> A
```

The Ollama model uses `http://host.docker.internal:11434` to connect from Docker to the local model service. The Chat Trigger, AI Agent, Ollama Chat Model, Simple Memory and Google Calendar retrieval node were added to the workflow.

Google Calendar authentication was not completed. The calendar retrieval node still displayed a warning, and event creation and end-to-end workflow testing remain pending.

| Task | Status |
|---|---|
| Docker and local n8n setup | Completed |
| Basic workflow execution | Completed |
| Chat Trigger and AI Agent setup | Configured |
| Ollama Chat Model and Simple Memory | Connected |
| Google Calendar retrieval node | Added; configuration incomplete |
| Google Calendar OAuth authentication | Incomplete |
| Calendar event creation and approval | Pending |
| Full AI Agent testing and final export | Pending |

To reopen n8n:

```powershell
docker start n8n
```

Visit [http://localhost:5678](http://localhost:5678).

## Final Exercise – Intelligent University Assistant

The final exercise proposes a university assistant that combines chat, RAG, Google Calendar, Google Sheets, Google Docs and Gmail. The intended system retrieves university information, checks calendar availability, creates events after approval, manages student records, generates documents and sends notifications.

The foundations were developed in the preceding parts. The complete integrated assistant has not yet been implemented or tested.

## Results and Observations

| Part | Result |
|---|---|
| A | Tool selection and multi-tool agent implementation demonstrated; an early calculation error was identified. |
| B | Memory saving demonstrated; final recall and restart tests require verification. |
| C | University handbook indexed successfully into 39 chunks. |
| D | Python Google Calendar integration developed; final API results require local verification. |
| E | Basic n8n workflow executed successfully; calendar-powered workflow partially configured. |

Practical evidence is documented in `notebooks/Lab_Sheet_06.ipynb` and the relevant screenshot folders under `outputs/screenshots/`, where available.

## Limitations

- The small local LLM can produce incorrect or malformed tool calls.
- Windows application automation depends on window focus and execution timing.
- RAG answers depend on the quality and relevance of retrieved passages.
- Google Calendar requires valid OAuth credentials and connectivity.
- The n8n calendar integration and final university assistant remain incomplete.

## Conclusion

This laboratory demonstrates the progression from a basic LLM to a tool-using AI agent capable of accessing external utilities, retaining information and retrieving document-grounded university knowledge. It also introduces OAuth-based calendar integration and low-code automation with n8n.

The practical highlights the importance of tool-result validation, reliable memory retrieval, secure credential handling and human approval for external actions. Future development will focus on completing and testing the n8n integration and extending the system into an intelligent university assistant.

## References

- PUSL 3205 – Lab Sheet 06: Building a Tool-Using AI Agent with Ollama.
- Lab 05 – Retrieval-Augmented Generation (RAG).
- [Ollama](https://ollama.com/)
- [LangChain](https://docs.langchain.com/)
- [Google Calendar API](https://developers.google.com/workspace/calendar/api/guides/overview)
- [Docker](https://docs.docker.com/)
- [n8n](https://docs.n8n.io/)
