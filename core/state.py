from langchain_core.messages import BaseMessage
from typing import Sequence, TypedDict, Any, Optional
from pydantic import BaseModel, Field

class State(TypedDict):
    """TypedDict for the entire state structure."""
    # The sequence of messages exchanged in the conversation
    messages: Sequence[BaseMessage]

    # The user's original query for data analysis
    user_query: str
    
    # The current process stage
    process_stage: str
    
    # The search results and analysis
    searcher_state: str
    
    # The code development state
    code_state: str
    
    # The visualization state
    visualization_state: str
    
    # The report content
    report_section: str
    
    # The identifier of the agent who sent the last message
    sender: str

    # Output from classification agent for routing
    classification_output: str

    # The dataframe used for analysis (optional)
    dataframe: Optional[Any]
    # Structured classification output from classification_agent
    classification_structured: Optional[Any]

    # Decision from process agent
    process_decision: str

    # Query analysis output
    query_analysis: str

    # Quality review output
    quality_review: str

    # Whether revision is needed
    needs_revision: bool

    # Process (for query_processing_node)
    process: str

class NoteState(BaseModel):
    """Pydantic model for the entire state structure."""
    messages: Sequence[BaseMessage] = Field(default_factory=list, description="List of message dictionaries")
    user_query: str = Field(default="", description="User's original query for data analysis")
    process_stage: str = Field(default="Classification", description="Current stage in the workflow")
    searcher_state: str = Field(default="", description="Current state of search results")
    code_state: str = Field(default="", description="Current state of code development")
    visualization_state: str = Field(default="", description="Current state of data visualization")
    report_section: str = Field(default="", description="Content of the report sections")
    sender: str = Field(default="", description="Identifier of the last message sender")
    dataframe: Optional[Any] = Field(default=None, description="Optional dataframe used for analysis")
    classification_structured: Optional[Any] = Field(default=None, description="Optional structured classification output")

    class Config:
        arbitrary_types_allowed = True  # Allow BaseMessage type without explicit validator
