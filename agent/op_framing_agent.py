
def op_framing(json_llm, previous_agent_output):
    """
    Summarize previous agent output in plain text for business context. No LLM call.
    """
    if not previous_agent_output:
        return "No previous output to summarize."
    # Simple summary logic
    summary = f"Business framing: Based on the analysis, key findings are:\n{previous_agent_output}\nRecommended actions: Review findings and take appropriate business decisions."
    return summary
