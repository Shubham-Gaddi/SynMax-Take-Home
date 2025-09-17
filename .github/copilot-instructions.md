# DATAGEN-v2: AI Coding Agent Instructions

## Project Architecture & Workflow
- **Multi-Agent System:** The project is built around a modular multi-agent workflow. Each agent specializes in a distinct phase of data analysis (Classification, Process/Supervisor, Search, Coder, Visualization, Report, Quality Review, Note, Refiner).
- **Workflow Orchestration:** The workflow is managed via LangGraph (`core/workflow.py`), with agent nodes and transitions defined in `core/node.py` and routing logic in `core/router.py`.
- **State Management:** Shared state is defined in `core/state.py` and passed between agents.
- **Agent Creation:** Each agent is instantiated via a factory function in its respective file (e.g., `agent/classification_agent.py` for the classification agent). All agents use the `create_agent` or `create_supervisor` functions from `create_agent.py`.

## Key Patterns & Conventions
- **First Agent:** The `classification_agent` is always the first agent run in the workflow (see `core/workflow.py` and `main.py`). It replaces the previous "hypothesis agent" and is responsible for classifying the user's query.
- **Agent Order:** The workflow sequence is: Classification → Process → Search → Coder → Visualization → Report (see `WorkflowManager` in `core/workflow.py`).
- **Agent Naming:** All agent creation functions follow the pattern `create_<agent>_agent` and are imported in `core/workflow.py`.
- **Tooling:** Agents use tools from the `tools/` directory (e.g., `FileEdit.py`, `basetool.py`, `internet.py`). Tools are passed to agents at creation.
- **State Graph:** The workflow is a directed graph; edges and conditional transitions are defined explicitly in `core/workflow.py` and `main.ipynb`.

## Developer Workflows
- **Run via Script:** Execute `main.py` for CLI operation. The user is prompted for input, which is classified and processed through the agent pipeline.
- **Run via Notebook:** Use `main.ipynb` for interactive development and debugging. The workflow and agent instantiation are visible in code cells.
- **Environment Setup:** Requires Python 3.10+, Conda environment, and environment variables set in `.env` (see `.env Example`).
- **Data Files:** Place input data in `data_storage/`. Default dataset is `OnlineSalesData.csv`.

## Integration Points
- **LLMs:** Uses LangChain and OpenAI GPT models, configured in `core/language_models.py`.
- **External Tools:** Integrates with Wikipedia, Arxiv, FireCrawl, and web scraping via `tools/internet.py`.
- **Custom Tools:** File/document management and code execution are handled by custom tools in `tools/`.

## Project-Specific Guidance
- **Agent Refactoring:** If adding or refactoring agents, update the agent creation and workflow order in `core/workflow.py` and ensure the correct agent is first.
- **State Fields:** When extending state, update `core/state.py` and ensure all agents handle new fields appropriately.
- **Debugging:** Use the logger (`logger.py`) for debugging; all major modules initialize logging.
- **API Keys:** Ensure all required API keys are set in `.env` before running.

## Example: Adding a New Agent
1. Create `agent/new_agent.py` with a `create_new_agent` function.
2. Import and instantiate in `core/workflow.py`.
3. Add node and edge to the workflow graph.
4. Update state handling if needed.

## References
- `README.md` and `CLAUDE.md` for high-level architecture and setup.
- `core/workflow.py` for workflow logic and agent order.
- `main.py` and `main.ipynb` for entry points and usage examples.

---
For questions or unclear conventions, review `README.md`, `CLAUDE.md`, and agent creation patterns in `agent/` and `core/` directories.