from typing import Dict, Any
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from core.state import State
from core.node import agent_node, statistical_node
from core.router import process_router
from agent.process_agent import create_process_agent
import os
from agent.misc_agent import create_visualization_agent, run_visualization_task
from agent.code_agent import create_code_agent
from agent.op_framing_agent import op_framing
from agent.report_agent import create_report_agent
from agent.classification_agent import classify_question
from agent.anomaly_agent import anomaly_detect
from agent.statistical_agent import statistical_analysis
from tools.FileEdit import read_document

class WorkflowManager:
    def __init__(self, language_models, working_directory):
        """
        Initialize the workflow manager with language models and working directory.
        
        Args:
            language_models (dict): Dictionary containing language model instances
            working_directory (str): Path to the working directory
        """
        self.language_models = language_models
        self.working_directory = working_directory
        self.workflow = None
        self.memory = None
        self.graph = None
        self.members = ["Classification", "Clustering", "Anomaly", "Statistical", "Miscellaneous", "OpFraming"]
        self.agents = self.create_agents(self.members)
        self.setup_workflow()

    def create_agents(self, members):
        """Create all system agents"""
        # Get language models
        llm = self.language_models["llm"]
        power_llm = self.language_models["power_llm"]
        json_llm = self.language_models["json_llm"]

        # Create agents dictionary
        agents = {}

        # Create agents in the order of our workflow
        from agent.classification_agent import classify_question
        agents["classification_agent"] = classify_question

        from agent.clustering_agent import cluster_data
        agents["clustering_agent"] = cluster_data

        agents["anomaly_agent"] = anomaly_detect

        agents["statistical_agent"] = statistical_analysis

        # Create miscellaneous/visualization agent (AgentExecutor)
        try:
            agents["misc_agent"] = create_visualization_agent(llm, members, self.working_directory)
        except Exception:
            # If misc agent creation fails, leave a placeholder and let runtime handle errors
            agents["misc_agent"] = None

        agents["op_framing_agent"] = op_framing

        return agents

    def setup_workflow(self):
        """Set up the workflow graph"""
        self.workflow = StateGraph(State)

        self.workflow.add_node("Classification", lambda state: agent_node(state, lambda s: self.agents["classification_agent"](self.language_models["llm"], s["user_query"]), "classification_agent"))
        self.workflow.add_node("Clustering", lambda state: agent_node(state, lambda s: self.agents["clustering_agent"](self.language_models["llm"], s.get("classification_output"), s.get("dataframe")), "clustering_agent"))
        self.workflow.add_node("Anomaly", lambda state: agent_node(state, lambda s: self.agents["anomaly_agent"](self.language_models["llm"], s.get("classification_output"), s.get("dataframe")), "anomaly_agent"))
        self.workflow.add_node("Statistical", lambda state: agent_node(state, lambda s: self.agents["statistical_agent"](self.language_models["llm"], s.get("classification_output"), s.get("dataframe")), "statistical_agent"))

        # Miscellaneous node: invoke the misc AgentExecutor once and surface its output
        def _misc_wrapper(state_dict):
            # Prefer the direct visualization helper when available
            try:
                llm = self.language_models.get("llm")
                user_q = state_dict.get("user_query") if isinstance(state_dict, dict) else None
                df = state_dict.get("dataframe") if isinstance(state_dict, dict) else None
                res = run_visualization_task(llm, user_q, df, self.working_directory)
                # If the helper returned a dict with visualizations, persist them into state
                if isinstance(state_dict, dict):
                    try:
                        if isinstance(res, dict):
                            state_dict["visualizations"] = res.get("visualizations", [])
                            state_dict["visualization_dir"] = res.get("visualization_dir", self.working_directory)
                    except Exception:
                        pass
                # Normalize result to a dict with 'output'
                if isinstance(res, dict) and "output" in res:
                    out_text = res["output"]
                    viz_dir = res.get("visualization_dir") or self.working_directory
                    viz_list = res.get("visualizations", [])
                    # Append visualization directory and file list for easy discovery
                    extra = f"\nVisualizations saved to: {viz_dir}"
                    if viz_list:
                        extra += ": " + ", ".join([os.path.basename(p) for p in viz_list])
                    return {"output": out_text + extra, "visualizations": viz_list, "visualization_dir": viz_dir}
                # If res is a string, return as-is
                if isinstance(res, str):
                    return {"output": res}
                return {"output": str(res)}
            except Exception as e:
                # Fallback to AgentExecutor if direct function fails or is unavailable
                agent_exec = self.agents.get("misc_agent")
                if agent_exec is None:
                    return {"output": f"Misc agent unavailable: {e}", "visualizations": [], "visualization_dir": self.working_directory}
                try:
                    result = agent_exec.invoke(dict(state_dict))
                except Exception as e2:
                    return {"output": f"Misc agent invocation failed: {e2}", "visualizations": [], "visualization_dir": self.working_directory}
                try:
                    if isinstance(result, dict) and "output" in result:
                        return result
                    return {"output": str(result)}
                except Exception:
                    return {"output": str(result)}

        self.workflow.add_node("Miscellaneous", lambda state: agent_node(state, _misc_wrapper, "misc_agent"))
        self.workflow.add_node("OpFraming", lambda state: agent_node(state, lambda s: self.agents["op_framing_agent"](self.language_models["llm"], s["messages"][-1].content if s["messages"] else ""), "op_framing_agent"))
        self.workflow.add_node("Report", lambda state: agent_node(state, lambda s: s["messages"][-1].content if s["messages"] else "", "report_agent"))

        # Set up initial workflow sequence - starting from Classification since we get input from user
        self.workflow.add_edge(START, "Classification")

        # Conditional edge: route to clustering or anomaly agent based on classification output
        def classification_router(state):
            output = state.get("messages", [])[-1].content if state.get("messages") else ""
            output_lower = output.lower()
            if "clustering requirement" in output_lower:
                return "Clustering"
            if "anomaly detection requirement" in output_lower or "anomaly requirement" in output_lower:
                return "Anomaly"
            if "miscellaneous" in output_lower or output_lower.strip() == "miscellaneous" or "misc" == output_lower.strip():
                return "Miscellaneous"
            if "statistical analysis requirement" in output_lower or "statistical requirement" in output_lower:
                return "Statistical"
            return "Statistical"  # Default to statistical if not matched

        self.workflow.add_conditional_edges("Classification", classification_router, {"Clustering": "Clustering", "Anomaly": "Anomaly", "Statistical": "Statistical", "Miscellaneous": "Miscellaneous"})
        self.workflow.add_edge("Clustering", "OpFraming")
        self.workflow.add_edge("Anomaly", "OpFraming")
        self.workflow.add_edge("Statistical", "OpFraming")
        self.workflow.add_edge("Miscellaneous", "OpFraming")

        # Only keep the required workflow sequence
        self.workflow.add_edge("OpFraming", "Report")
        self.workflow.add_edge("Report", END)

        # Compile workflow
        self.memory = MemorySaver()
        self.graph = self.workflow.compile()

    def get_graph(self):
        """Return the compiled workflow graph"""
        return self.graph
