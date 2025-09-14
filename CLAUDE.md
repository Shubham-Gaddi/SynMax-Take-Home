# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DATAGEN is an advanced AI-powered data analysis and research platform that uses a multi-agent system architecture. It leverages LangChain, LangGraph, OpenAI GPT models, and specialized agents to perform automated data analysis, visualization, and report generation.

## Setup and Installation

### Environment Setup
1. Create conda environment:
```bash
conda create -n data_assistant python=3.10
conda activate data_assistant
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Environment Variables:
- Copy `.env Example` to `.env`
- Required variables:
  - `OPENAI_API_KEY`: Essential for system operation
  - `WORKING_DIRECTORY`: Data storage path (default: `./data_storage/`)
  - `CONDA_PATH`: Anaconda installation path
  - `CONDA_ENV`: Environment name (default: `data_assistant`)
  - `CHROMEDRIVER_PATH`: ChromeDriver executable path
- Optional variables:
  - `FIRECRAWL_API_KEY`: Enhances query capabilities
  - `LANGCHAIN_API_KEY`: For monitoring and tracing

### Running the System

#### Jupyter Notebook (Recommended)
```bash
jupyter notebook
# Open main.ipynb and run all cells
```

#### Python Script
```bash
python main.py
```

## Architecture

### Core Components

**Multi-Agent System Structure:**
- `core/workflow.py`: Orchestrates the entire workflow using LangGraph
- `core/state.py`: Defines system state and data structures
- `core/node.py`: Implements workflow nodes and agent interactions
- `core/router.py`: Handles decision routing between agents
- `core/language_models.py`: Manages LLM configurations

**Specialized Agents:**
- `query_analysis_agent`: Analyzes and interprets user data analysis queries
- `process_agent`: Supervises the analysis process and coordinates responses
- `visualization_agent`: Creates data visualizations that address the user query
- `code_agent`: Writes analysis code specific to answering the user's question
- `search_agent`: Finds relevant research and methodologies related to the query
- `report_agent`: Writes comprehensive responses that directly answer the user's query
- `quality_review_agent`: Ensures responses properly address the original question
- `note_agent`: Tracks progress toward answering the user's query
- `refiner_agent`: Refines and improves the final response

**Tools System:**
- `tools/basetool.py`: Base tool interface
- `tools/FileEdit.py`: File editing capabilities
- `tools/internet.py`: Web search and data collection

### Workflow Process

The system uses a state graph that manages:
1. Query processing and analysis
2. Direct analysis execution based on user query
3. Processing (analysis, visualization, search, reporting)
4. Quality review
5. Revision as needed

**Query Types Supported:**
- **Pattern Recognition**: Clustering, correlations, trends, seasonal patterns
- **Anomaly Detection**: Outliers, rule violations, unusual patterns
- **Causal Analysis**: Plausible causes behind relationships (with caveats)

## Data Handling

**Input Requirements:**
- Place CSV files in `data_storage/` directory
- Default dataset: `OnlineSalesData.csv`
- Modify `user_input` in `main.py` or final cell of `main.ipynb` to specify different datasets

**User Input Format:**
```python
user_input = '''
datapath:YourDataName.csv
[Your specific data analysis query here]
Examples:
- "Identify seasonal patterns and correlations between product categories"
- "Detect anomalies in sales data that might indicate data quality issues"
- "Analyze what factors might be causing the observed customer churn patterns"
'''
```

## Key Dependencies

- **LangChain ecosystem**: Core framework (`langchain`, `langchain-core`, `langchain-community`, `langchain-openai`)
- **LangGraph**: Workflow orchestration (`langgraph`)
- **Data processing**: `pandas`
- **Web capabilities**: `selenium`, `beautifulsoup4`, `firecrawl-py`
- **Research tools**: `arxiv`, `wikipedia`
- **Configuration**: `python-dotenv`

## Important Notes

**System Warnings:**
- The system may modify analyzed data - backup data before use
- Requires sufficient OpenAI API credits for multiple API calls
- Processing time varies based on task complexity
- Runtime can be extended depending on data size and complexity

**Current Known Issues:**
- OpenAI Internal Server Error (Error code: 500)
- NoteTaker efficiency needs improvement
- Overall runtime optimization needed
- Refiner agent requires enhancement

**Configuration:**
- System supports recursion limit of 3000 for complex workflows
- Uses LangChain tracing for monitoring (when API key provided)
- Thread-based conversation management with memory persistence