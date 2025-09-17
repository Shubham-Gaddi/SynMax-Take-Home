from typing import Any
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage, ToolMessage
from openai import InternalServerError
from core.state import State
import logging
import json
import re
import os
from pathlib import Path
from langchain.agents import AgentExecutor

# Set up logger
logger = logging.getLogger(__name__)

def agent_node(state: State, agent, name: str) -> State:
    """
    Generic agent node for workflow. Invokes the agent and updates state.
    """
    logger.info(f"Processing agent: {name}")
    try:
        info_keys = list(state.keys()) if isinstance(state, dict) else 'non-dict'
        logger.info(f"Calling agent '{name}' with state keys: {info_keys}")
        # Removed debug console prints; rely on logger at INFO level
        # Log dataframe presence and basic info for debugging
        try:
            if isinstance(state, dict) and "dataframe" in state:
                df = state.get("dataframe")
                try:
                    # Avoid importing pandas at top-level
                    import pandas as _pd
                    if isinstance(df, _pd.DataFrame):
                        logger.info(f"Dataframe present for agent '{name}': shape={df.shape}, columns={list(df.columns)[:10]}")
                        # No console prints; rely on logger for diagnostics
                    else:
                        logger.info(f"Dataframe present but not a DataFrame for agent '{name}': type={type(df)}")
                except Exception:
                    logger.info(f"Dataframe present for agent '{name}' of type: {type(df)}")
            else:
                logger.info(f"No dataframe found in state for agent '{name}'")
        except Exception as _e:
            logger.error(f"Error inspecting state for agent '{name}': {_e}")
        # Pass dataframe as a parameter if present and agent expects it
        # Call the agent with the full state. Workflow should supply any model objects via closures
        result = agent(state)
        logger.info(f"Agent '{name}' result: {result}")
        # If result is a string, treat as output
        if isinstance(result, str):
            output = result
        elif isinstance(result, dict) and "output" in result:
            output = result["output"]
        else:
            output = str(result)
        cleaned_output = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', output)
        # Truncate output to 2000 characters
        if len(cleaned_output) > 2000:
            cleaned_output = cleaned_output[:2000] + "... [truncated]"
        messages = list(state["messages"])
        messages.append(AIMessage(content=cleaned_output, name=name))
        state["messages"] = messages
        # If agent returned visualization metadata, append a dedicated message so downstream reporting can find it
        try:
            if isinstance(result, dict) and ("visualization_dir" in result or "visualizations" in result):
                viz_dir = result.get("visualization_dir", "")
                viz_list = result.get("visualizations", [])
                viz_text = f"Visualizations saved to: {viz_dir}"
                if viz_list:
                    viz_text += ": " + ", ".join([os.path.basename(p) for p in viz_list])
                viz_name = f"{name}_visuals"
                messages = list(state["messages"])
                messages.append(AIMessage(content=viz_text, name=viz_name))
                state["messages"] = messages
        except Exception:
            logger.debug("Failed to append visualization metadata message")
        # Store classification output for downstream agents
        if name == "classification_agent":
            # If the agent returned a structured dict, save it under classification_structured
            try:
                import ast
                parsed = None
                if isinstance(result, dict):
                    parsed = result
                else:
                    # Try to interpret cleaned_output as dict-like string
                    try:
                        parsed = ast.literal_eval(cleaned_output)
                    except Exception:
                        parsed = None
                if isinstance(parsed, dict):
                    state["classification_structured"] = parsed
                    # Also keep a simple string for backward compatibility
                    state["classification_output"] = str(parsed.get("raw", cleaned_output))
                else:
                    state["classification_output"] = cleaned_output
            except Exception as _e:
                logger.error(f"Error parsing classification output: {_e}")
                state["classification_output"] = cleaned_output
        # Always preserve dataframe in state
        if "dataframe" in state:
            state["dataframe"] = state["dataframe"]
        # If the agent returned a dict with additional stateful keys (e.g., visualizations), merge them into state
        try:
            if isinstance(result, dict):
                for k, v in result.items():
                    if k == "output":
                        continue
                    try:
                        state[k] = v
                    except Exception:
                        logger.debug(f"Could not set state key '{k}' from agent result")
        except Exception:
            logger.debug("No additional result keys to merge into state")
        return state
    except Exception as e:
        logger.error(f"Error in agent_node: {e}", exc_info=True)
        messages = list(state["messages"])
        error_msg = f"Agent '{name}' failed: {str(e)}"
        messages.append(AIMessage(content=error_msg, name=name))
        state["messages"] = messages
        if name == "classification_agent":
            state["classification_output"] = error_msg
        if "dataframe" in state:
            state["dataframe"] = state["dataframe"]
        return state
from typing import Any
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage, ToolMessage
from openai import InternalServerError
from core.state import State
import logging
import json
import re
import os
from pathlib import Path
from langchain.agents import AgentExecutor

# Set up logger
logger = logging.getLogger(__name__)

def create_message(message: dict, name: str) -> BaseMessage:
    """
    Create a BaseMessage object based on the message type.
    """
    content = message.get("content", "")
    message_type = message.get("type", "").lower()
    logger.debug(f"Creating message of type {message_type} for {name}")
    return HumanMessage(content=content) if message_type == "human" else AIMessage(content=content, name=name)

def clustering_agent_node(state: State, agent: AgentExecutor, name: str) -> State:
    """
    Process the clustering agent's action and update the entire state.
    """
    logger.info(f"Processing clustering agent: {name}")
    try:
        current_messages = state.get("messages", [])
        head_messages, tail_messages = [], []
        if len(current_messages) > 6:
            head_messages = list(current_messages[:2])
            tail_messages = list(current_messages[-2:])
            state = {**state, "messages": list(current_messages[2:-2])}
            logger.debug("Trimmed messages for processing")
        result = agent.invoke(dict(state))
        logger.debug(f"Clustering agent {name} result: {result}")
        output = result["output"] if isinstance(result, dict) and "output" in result else str(result)
        cleaned_output = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', output)
        try:
            parsed_output = json.loads(cleaned_output)
        except Exception:
            parsed_output = {}
        logger.debug(f"Parsed output: {parsed_output}")
        new_messages = [create_message(msg, name) for msg in parsed_output.get("messages", [])]
        messages = new_messages if new_messages else list(current_messages)
        combined_messages = list(head_messages) + list(messages) + list(tail_messages)
        updated_state: State = {
            "messages": combined_messages,
            "query_analysis": str(parsed_output.get("query_analysis", state.get("query_analysis", ""))),
            "user_query": str(parsed_output.get("user_query", state.get("user_query", ""))),
            "process": str(parsed_output.get("process", state.get("process", ""))),
            "process_decision": str(parsed_output.get("process_decision", state.get("process_decision", ""))),
            "visualization_state": str(parsed_output.get("visualization_state", state.get("visualization_state", ""))),
            "searcher_state": str(parsed_output.get("searcher_state", state.get("searcher_state", ""))),
            "code_state": str(parsed_output.get("code_state", state.get("code_state", ""))),
            "report_section": str(parsed_output.get("report_section", state.get("report_section", ""))),
            "quality_review": str(parsed_output.get("quality_review", state.get("quality_review", ""))),
            "needs_revision": bool(parsed_output.get("needs_revision", state.get("needs_revision", False))),
            "sender": 'clustering_agent',
            "classification_output": str(parsed_output.get("classification_output", state.get("classification_output", ""))),
            "process_stage": str(parsed_output.get("process_stage", state.get("process_stage", "")))
        }
        # preserve dataframe if present
        if "dataframe" in state:
            updated_state["dataframe"] = state.get("dataframe")
        logger.info("Updated state successfully")
        return updated_state
    except Exception as e:
        logger.error(f"Error in clustering_agent_node: {e}", exc_info=True)
        return _create_error_state(state, AIMessage(content=f"Error: {str(e)}", name=name), name, "clustering agent error")

def _create_error_state(state: State, error_message: AIMessage, name: str, error_type: str) -> State:
    """
    Create an error state when an exception occurs.
    """
    logger.info(f"Creating error state for {name}: {error_type}")
    error_state: State = {
        "messages": list(state.get("messages", [])) + [error_message],
        "query_analysis": str(state.get("query_analysis", "")),
        "user_query": str(state.get("user_query", "")),
        "process": str(state.get("process", "")),
        "process_decision": str(state.get("process_decision", "")),
        "visualization_state": str(state.get("visualization_state", "")),
        "searcher_state": str(state.get("searcher_state", "")),
        "code_state": str(state.get("code_state", "")),
        "report_section": str(state.get("report_section", "")),
        "quality_review": str(state.get("quality_review", "")),
        "needs_revision": bool(state.get("needs_revision", False)),
        "sender": name,
        "classification_output": str(state.get("classification_output", "")),
        "process_stage": str(state.get("process_stage", ""))
    }
    if "dataframe" in state:
        error_state["dataframe"] = state.get("dataframe")
    # preserve structured classification if present
    if "classification_structured" in state:
        error_state["classification_structured"] = state.get("classification_structured")
    return error_state

def human_review_node(state: State) -> State:
    """
    Display current state to the user and update the state based on user input.
    Includes error handling for robustness.
    """
    try:
        print("Current research progress:")
        print(state)
        print("\nDo you need additional analysis or modifications?")
        while True:
            user_input = input("Enter 'yes' to continue analysis, or 'no' to end the research: ").lower()
            if user_input in ['yes', 'no']:
                break
            print("Invalid input. Please enter 'yes' or 'no'.")
        if user_input == 'yes':
            while True:
                additional_request = input("Please enter your additional analysis request: ").strip()
                if additional_request:
                    state["messages"] = list(state.get("messages", [])) + [HumanMessage(content=additional_request)]
                    state["needs_revision"] = True
                    break
                print("Request cannot be empty. Please try again.")
        else:
            state["needs_revision"] = False
        state["sender"] = "human"
        logger.info("Human review completed successfully.")
        return state
    except KeyboardInterrupt:
        logger.warning("Human review interrupted by user.")
        # Return a valid State with error message
        error_message = AIMessage(content="Human review interrupted by user.", name="human")
        state["messages"] = list(state.get("messages", [])) + [error_message]
        state["sender"] = "human"
        return state
    except Exception as e:
        logger.error(f"An error occurred during human review: {str(e)}", exc_info=True)
        error_message = AIMessage(content=f"Error: {str(e)}", name="human")
        state["messages"] = list(state.get("messages", [])) + [error_message]
        state["sender"] = "human"
        return state
    
def statistical_node(state: State, agent: AgentExecutor, name: str) -> State:
    """
    Read MD file contents and PNG file names from the specified storage path,
    add them as report materials to a new message,
    then process with the agent and update the original state.
    If token limit is exceeded, use only MD file names instead of full content.
    """
    try:
        # Get storage path
        storage_path = Path(os.getenv('STORAGE_PATH', './data_storage/'))

        # Collect materials
        materials = []
        md_files = list(storage_path.glob("*.md"))
        png_files = list(storage_path.glob("*.png"))

        # Process MD files
        for md_file in md_files:
            with open(md_file, "r", encoding="utf-8") as f:
                materials.append(f"MD file '{md_file.name}':\n{f.read()}")

        # Process PNG files
        materials.extend(f"PNG file: '{png_file.name}'" for png_file in png_files)

        # Combine materials
        combined_materials = "\n\n".join(materials)
        report_content = f"Report materials:\n{combined_materials}"

        # Create statistical state
        statistical_state = dict(state)
        statistical_state["messages"] = [BaseMessage(content=report_content)]

        try:
            # Attempt to invoke agent with full content
            result = agent.invoke(dict(statistical_state))
        except Exception as e:
            # If token limit is exceeded, retry with only MD file names
            logger.warning(f"Token limit exceeded: {e}. Retrying with MD file names only.")
            md_file_names = [f"MD file: '{md_file.name}'" for md_file in md_files]
            png_file_names = [f"PNG file: '{png_file.name}'" for png_file in png_files]

            simplified_materials = "\n".join(md_file_names + png_file_names)
            simplified_report_content = f"Report materials (file names only):\n{simplified_materials}"

            statistical_state["messages"] = [BaseMessage(content=simplified_report_content)]
            result = agent.invoke(dict(statistical_state))

        # Update original state
        state["messages"] = list(state["messages"]) + [AIMessage(content=str(result), name=name)]
        state["sender"] = name
        # Ensure all required keys are present
        for key in [
            "user_query", "process_stage", "searcher_state", "code_state", "visualization_state", "report_section", "sender", "classification_output", "process_decision", "query_analysis", "quality_review", "needs_revision", "process"]:
            if key not in state:
                state[key] = "" if key != "needs_revision" else False
        logger.info("Statistical node processing completed")
        return state
    except Exception as e:
        logger.error(f"Error occurred while processing statistical node: {str(e)}", exc_info=True)
        state["messages"] = list(state["messages"]) + [AIMessage(content=f"Error: {str(e)}", name=name)]
        state["sender"] = name
        for key in [
            "user_query", "process_stage", "searcher_state", "code_state", "visualization_state", "report_section", "sender", "classification_output", "process_decision", "query_analysis", "quality_review", "needs_revision", "process"]:
            if key not in state:
                state[key] = "" if key != "needs_revision" else False
        return state
    
logger.info("Agent processing module initialized")