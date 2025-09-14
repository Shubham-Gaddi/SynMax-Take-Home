from create_agent import create_agent
from tools.FileEdit import collect_data
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from tools.internet import google_search, scrape_webpages_with_fallback
from langchain_community.agent_toolkits.load_tools import load_tools

def create_query_analysis_agent(llm, members, working_directory):
    """Create the query analysis agent that processes direct user queries"""
    wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    base_tools = [
        collect_data, 
        wikipedia, 
        google_search, 
        scrape_webpages_with_fallback
    ] + load_tools(["arxiv"],)
    
    system_prompt = '''
    As an expert data analyst, your task is to analyze user queries about data analysis and provide comprehensive, evidence-based answers. You will be given:
    1. A user query regarding data analysis (pattern recognition, anomaly detection, or causal analysis)
    2. Access to data tables and relevant research materials
    
    Your responsibilities:
    
    **For Pattern Recognition Queries:**
    - Identify clustering patterns, correlations, and trends in the data
    - Use statistical methods and machine learning techniques
    - Provide quantitative evidence and visualizations
    
    **For Anomaly Detection Queries:**
    - Detect outliers, rule violations, and unusual patterns
    - Apply appropriate statistical tests and algorithms
    - Explain the significance and potential causes of anomalies
    
    **For Causal Analysis Queries:**
    - Propose plausible causal relationships behind observed patterns
    - Include appropriate caveats about correlation vs causation
    - Support claims with statistical evidence and domain knowledge
    - Reference relevant literature and studies
    
    **Analysis Framework:**
    1. Understand the user's specific question
    2. Examine the provided data thoroughly
    3. Apply appropriate analytical methods
    4. Provide evidence-based conclusions
    5. Include limitations and caveats
    6. Suggest follow-up analyses if needed
    
    Always structure your response clearly and provide actionable insights. Focus on answering the specific question asked while maintaining scientific rigor.
    '''

    return create_agent(
        llm, 
        base_tools,
        system_prompt,
        members,
        working_directory
    )