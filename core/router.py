from core.state import State
from typing import Literal, Union, Dict, List, Optional
from langchain_core.messages import AIMessage
import logging
import json
import re

# Set up logger
logger = logging.getLogger(__name__)

# Define types for node routing
NodeType = Literal['Visualization', 'Search', 'Coder', 'Report', 'Process', 'NoteTaker', 'QueryAnalysis', 'QualityReview']
ProcessNodeType = Literal['Coder', 'Search', 'Visualization', 'Report', 'Process', 'Refiner']

def query_analysis_router(state: State) -> NodeType:
    """
    Route based on the presence of query analysis in the state.

    Args:
        state (State): The current state of the system.

    Returns:
        NodeType: 'QueryAnalysis' if no query analysis exists, otherwise 'Process'.
    """
    logger.info("Entering query_analysis_router")
    query_analysis: Union[AIMessage, str, None] = state.get("query_analysis")
    
    try:
        if isinstance(query_analysis, AIMessage):
            analysis_content = query_analysis.content
            logger.debug("Query analysis is an AIMessage")
        elif isinstance(query_analysis, str):
            analysis_content = query_analysis
            logger.debug("Query analysis is a string")
        else:
            analysis_content = ""
            logger.warning(f"Unexpected query analysis type: {type(query_analysis)}")
            
        if not isinstance(analysis_content, str):
            analysis_content = str(analysis_content)
            logger.warning("Converting query analysis content to string")
    except Exception as e:
        logger.error(f"Error processing query analysis: {e}")
        analysis_content = ""
    
    result = "QueryAnalysis" if not analysis_content.strip() else "Process"
    logger.info(f"query_analysis_router decision: {result}")
    return result

def QualityReview_router(state: State) -> NodeType:
    """
    Route based on the quality review outcome and process decision.

    Args:
    state (State): The current state of the system.

    Returns:
    NodeType: The next node to route to based on the quality review and process decision.
    """
    logger.info("Entering QualityReview_router")
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    
    # Check if revision is needed
    if (last_message and 'REVISION' in str(last_message.content)) or state.get("needs_revision", False):
        previous_node = state.get("last_sender", "")
        revision_routes = {
            "Visualization": "Visualization",
            "Search": "Search",
            "Coder": "Coder",
            "Report": "Report"
        }
        result = revision_routes.get(previous_node, "NoteTaker")
        logger.info(f"Revision needed. Routing to: {result}")
        return result
    
    else:
        return "NoteTaker"
    

def process_router(state: State) -> ProcessNodeType:
    """
    Route based on the process decision in the state.

    Args:
        state (State): The current state of the system.

    Returns:
        ProcessNodeType: The next process node to route to based on the process decision.
    """
    logger.info("Entering process_router")
    process_decision: Union[AIMessage, Dict, str, None] = state.get("process_decision", "")
    
    decision_str: str = ""
    
    try:
        if isinstance(process_decision, AIMessage):
            logger.debug("Process decision is an AIMessage")
            content = process_decision.content.strip()
            
            # Handle different content formats
            try:
                # First, try to parse as direct JSON
                if content.startswith('{') and content.endswith('}'):
                    # Clean up the string for JSON parsing
                    json_content = content.replace("'", '"')
                    # Handle common JSON issues
                    json_content = re.sub(r'(\w+):', r'"\1":', json_content)  # Ensure keys are quoted
                    json_content = re.sub(r':\s*([^",\{\}\[\]]+)(?=[,\}])', r': "\1"', json_content)  # Quote unquoted values
                    
                    decision_dict = json.loads(json_content)
                    decision_str = str(decision_dict.get('next', ''))
                    logger.debug(f"Parsed JSON decision: {decision_str}")
                else:
                    raise json.JSONDecodeError("Not a JSON object", content, 0)
                    
            except (json.JSONDecodeError, Exception):
                # Fallback: extract using regex patterns
                # Try multiple patterns to extract 'next' value
                patterns = [
                    r"['\"]next['\"]:\s*['\"]([^'\"]+)['\"]",  # Standard format
                    r"next['\"]?\s*:\s*['\"]([^'\"]+)['\"]",   # Without quotes on key
                    r"'next':\s*'([^']+)'",                   # Single quotes
                    r'"next":\s*"([^"]+)"',                   # Double quotes
                ]
                
                decision_str = ""
                for pattern in patterns:
                    match = re.search(pattern, content)
                    if match:
                        decision_str = match.group(1)
                        logger.debug(f"Extracted decision using regex: {decision_str}")
                        break
                
                if not decision_str:
                    logger.warning(f"Could not parse decision from content: {content[:200]}...")
                    decision_str = ""
                    
        elif isinstance(process_decision, dict):
            decision_str = str(process_decision.get('next', ''))
            logger.debug(f"Dict decision: {decision_str}")
        else:
            decision_str = str(process_decision)
            logger.debug(f"String decision: {decision_str}")
    except Exception as e:
        logger.error(f"Error processing decision: {e}")
        decision_str = ""
    
    # Define valid decisions
    valid_decisions = {"Coder", "Search", "Visualization", "Report"}
    
    if decision_str in valid_decisions:
        logger.info(f"Valid process decision: {decision_str}")
        return decision_str
    
    if decision_str == "FINISH":
        # Check if we have actually completed the necessary analysis steps
        has_code = bool(state.get("code_state", "").strip())
        has_visualization = bool(state.get("visualization_state", "").strip())
        has_report = bool(state.get("report_section", "").strip())
        
        logger.info(f"FINISH requested. Analysis status: code={has_code}, viz={has_visualization}, report={has_report}")
        
        if has_code and has_visualization and has_report:
            logger.info("All analysis components completed. Proceeding to Refiner.")
            return "Refiner"
        else:
            logger.warning("FINISH requested but analysis incomplete. Continuing with Process.")
            missing_components = []
            if not has_code:
                missing_components.append("Coder")
            if not has_visualization:
                missing_components.append("Visualization")
            if not has_report:
                missing_components.append("Report")
            
            logger.info(f"Missing components: {missing_components}. Routing to first missing component.")
            return missing_components[0] if missing_components else "Process"
    
    # If decision_str is empty or not a valid decision, return "Process"
    if not decision_str or decision_str not in valid_decisions:
        logger.warning(f"Invalid or empty process decision: {decision_str}. Defaulting to 'Process'.")
        return "Process"
    
    # Default to "Process"
    logger.info("Defaulting to 'Process'")
    return "Process"

logger.info("Router module initialized")
