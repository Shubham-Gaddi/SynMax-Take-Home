from core.state import State
from typing import Literal, Union, Dict, List, Optional
from langchain_core.messages import AIMessage
import logging
import json
import re

# Set up logger
logger = logging.getLogger(__name__)

# Define types for node routing
NodeType = Literal['Classification', 'Process', 'Search', 'Coder', 'Visualization', 'Report']
ProcessNodeType = Literal['Classification', 'Process', 'Search', 'Coder', 'Visualization', 'Report']

def process_router(state: State) -> ProcessNodeType:
    """
    Simple linear router that follows a fixed sequence.
    Args:
        state (State): The current state of the system.
    Returns:
        ProcessNodeType: The next stage in the sequence.
    """
    logger.info("Entering process_router")
    stages: List[ProcessNodeType] = ["Classification", "Process", "Search", "Coder", "Visualization", "Report"]
    
    current_stage = state.get("process_stage", "Classification")
    
    if current_stage not in stages:
        logger.info("Starting workflow with Classification")
        return "Classification"
        
    try:
        current_index = stages.index(current_stage)
        if current_index < len(stages) - 1:
            next_stage = stages[current_index + 1]
            logger.info(f"Moving to next stage: {next_stage}")
            state["process_stage"] = next_stage
            return next_stage
    except ValueError:
        logger.warning(f"Invalid stage {current_stage}, starting with Classification")
        return "Classification"
    
    logger.info("Workflow complete, returning Report")
    return "Report"

logger.info("Router module initialized")
