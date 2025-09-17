def classify_question(llm, user_input):
    """
    Call the LLM to classify the user query into category, fields, and method.
    Returns a structured dict: {category, fields, method, raw}
    """
    from langchain_core.messages import SystemMessage, HumanMessage
    import logging
    logger = logging.getLogger("classification_agent")
    system_prompt = (
        "You are an expert classifier. Return output in the following simple plain-text form or a plain dict-like string:\n"
        "Category: <Clustering Requirement|Anomaly Detection Requirement|Statistical Analysis Requirement>\n"
        "Fields: col1, col2 (optional)\n"
        "Method: <optional method>\n"
        "Keep the response concise."
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_input)]
    logger.info("Calling LLM for classification")
    raw = ""
    try:
        raw = llm.invoke(messages)
    except Exception as e:
        logger.error(f"LLM call failed: {e}. Falling back to heuristic classifier.")
        # Fallback heuristics
        text = user_input.lower()
        if "cluster" in text or "segment" in text:
            raw = "Category: Clustering Requirement\nFields: auto-detect\nMethod: KMeans"
        elif "anomal" in text or "outlier" in text:
            raw = "Category: Anomaly Detection Requirement\nFields: auto-detect\nMethod: IsolationForest"
        else:
            raw = "Category: Statistical Analysis Requirement\nFields: scheduled_quantity\nMethod: descriptive_statistics"

    # Normalize raw to string
    if not isinstance(raw, str) and hasattr(raw, 'content'):
        try:
            raw = raw.content
        except Exception:
            raw = str(raw)

    # Parse the raw output into structured pieces
    import re
    category = "Statistical Analysis Requirement"
    fields = []
    method = ""
    for line in str(raw).splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"Category:\s*(.*)", line, re.IGNORECASE)
        if m:
            category = m.group(1).strip()
            continue
        m = re.match(r"Fields:\s*(.*)", line, re.IGNORECASE)
        if m:
            fields = [f.strip() for f in m.group(1).split(",") if f.strip()]
            continue
        m = re.match(r"Method:\s*(.*)", line, re.IGNORECASE)
        if m:
            method = m.group(1).strip()
            continue

    structured = {
        "category": category,
        "fields": fields,
        "method": method,
        "raw": str(raw)
    }
    logger.info(f"Classification structured result: {structured}")
    return structured
