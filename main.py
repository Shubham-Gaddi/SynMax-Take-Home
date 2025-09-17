#!/usr/bin/env python3

import os
from typing import Dict, Any
from logger import setup_logger
from langchain_core.messages import HumanMessage

from load_cfg import OPENAI_API_KEY, LANGCHAIN_API_KEY, WORKING_DIRECTORY
from core.workflow import WorkflowManager
from core.language_models import LanguageModelManager


class MultiAgentSystem:
    def __init__(self):
        self.logger = setup_logger()
        self.setup_environment()
        self.lm_manager = LanguageModelManager()
        self.workflow_manager = WorkflowManager(
            language_models=self.lm_manager.get_models(),
            working_directory=WORKING_DIRECTORY,
        )

    def setup_environment(self):
        """Initialize environment variables"""
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
        os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ["LANGCHAIN_PROJECT"] = "Multi-Agent Data Analysis System"

        if not os.path.exists(WORKING_DIRECTORY):
            os.makedirs(WORKING_DIRECTORY)
            self.logger.info(f"Created working directory: {WORKING_DIRECTORY}")

    def run(self, user_input: str) -> None:
        """Run the multi-agent system with user input"""
        import pandas as pd
        data_path = os.path.join("data_storage", "pipeline_data.parquet")
        df = pd.read_parquet(data_path)
        graph = self.workflow_manager.get_graph()
        events = graph.stream(
            {
                "messages": [HumanMessage(content=user_input)],
                "user_query": user_input,
                "dataframe": df,
                "llm": self.lm_manager.get_models()["llm"],
                "process_stage": "Classification",
                "visualization_state": "",
                "searcher_state": "",
                "code_state": "",
                "report_section": "",
                "sender": "",
                "query_analysis": "",
                "process_decision": "",
                "needs_revision": False,
                "process": "",
                "quality_review": "",
                "agent_scratchpad": "",
                "intermediate_steps": [],
            },
            {"configurable": {"thread_id": "1"}, "recursion_limit": 3000},
            stream_mode="values",
            debug=False,
        )

        # Print workflow progress messages
        print(f"Input query: {user_input}")
        progress_map = {
            "classification_agent": "Classifying user request",
            "anomaly_agent": "Running Anomaly Detection",
            "process_agent": "Running Search",
            "searcher_agent": "Writing Code",
            "code_agent": "Building Visualizations",
            "visualization_agent": "Reviewing Information",
            "report_agent": "Final Output and Report"
        }
        shown_stages = set()
        final_report = None
        visualization_messages = []
        last_event = None
        for event in events:
            last_event = event
            message = event["messages"][-1]
            if hasattr(message, "name") and message.name in progress_map and message.name not in shown_stages:
                print(f"- {progress_map[message.name]}")
                shown_stages.add(message.name)
            if hasattr(message, "name") and message.name == "report_agent":
                final_report = message
            # Capture explicit visualization metadata messages added by misc_agent (name endswith '_visuals')
            if hasattr(message, "name") and str(message.name).endswith("_visuals"):
                # message.content may be a human-readable sentence or JSON; prefer absolute paths if present
                visualization_messages.append(message.content)
        print("\n===== FINAL REPORT =====\n")
        def pretty_print_report(content: str) -> str:
            # Extract 'Business framing:' or common typo 'Business farming:' inner content (keep contents but drop the label),
            # then remove the 'Recommended actions' label. Also remove any 'Review findings' sentence.
            import re
            try:
                # Match the block and capture content between the label and 'Recommended actions'
                m = re.search(r"(?is)(?:business\s+framing:|business\s+farming:)\s*(.*?)(?:recommended actions[:]?)", content)
                if m:
                    # Replace the whole matched block with the captured inner content (strip trailing/leading whitespace)
                    inner = m.group(1).strip()
                    content = content[:m.start()] + inner + content[m.end():]

                # Remove any sentence starting with 'Review findings' (case-insensitive) up to the sentence terminator
                content = re.sub(r"(?i)review findings[^.?!]*[.?!]?", "", content)
            except Exception:
                pass
            # Try JSON first
            try:
                import json
                parsed = json.loads(content)
                return json.dumps(parsed, indent=2, ensure_ascii=False)
            except Exception:
                pass

            # Otherwise, normalize spacing for plain text
            # Split on double-newlines or single newlines and re-join with clean paragraphs
            try:
                lines = [ln.rstrip() for ln in content.splitlines()]
                # Collapse multiple blank lines
                paragraphs = []
                cur = []
                for ln in lines:
                    if ln.strip() == "":
                        if cur:
                            paragraphs.append(" ".join(cur).strip())
                            cur = []
                    else:
                        cur.append(ln.strip())
                if cur:
                    paragraphs.append(" ".join(cur).strip())

                # Join paragraphs with double newlines for readability
                return "\n\n".join(paragraphs)
            except Exception:
                # Fallback: return raw content
                return content

        printable_report = None
        if final_report and hasattr(final_report, "content"):
            printable_report = pretty_print_report(final_report.content)
            print(printable_report)
        else:
            print("No final report was generated.")

        # If any visualization messages were captured, print them for easy discovery
        try:
            if visualization_messages:
                print("\n----- Visualizations -----\n")
                for vm in visualization_messages:
                    # If vm looks like a list or JSON, try to parse; otherwise print as-is
                    try:
                        import json
                        parsed = json.loads(vm)
                        if isinstance(parsed, dict) and parsed.get("visualizations"):
                            for p in (parsed.get("visualizations") or []):
                                print(os.path.abspath(p))
                            continue
                    except Exception:
                        pass
                    # Fallback: print the message content directly
                    print(vm)
            else:
                # Fallback: inspect final event state for visualization metadata
                try:
                    viz_list = []
                    viz_dir = None
                    if last_event is not None:
                        viz_list = last_event.get("visualizations") or last_event.get("visualization_list") or []
                        viz_dir = last_event.get("visualization_dir") or last_event.get("visualizations_dir") or None
                    if viz_list:
                        print("\n----- Visualizations -----\n")
                        # Print absolute paths for convenience
                        base = viz_dir or os.path.join(os.getcwd(), "data_storage", "visualizations")
                        for p in viz_list:
                            # If filenames were saved with full path, use them; otherwise join with base
                            full = p if os.path.isabs(p) else os.path.abspath(os.path.join(base, os.path.basename(p)))
                            print(full)
                        print(f"\nVisualizations directory: {os.path.abspath(base)}")
                except Exception:
                    pass
        except Exception:
            pass

        # Augment the final output with dataset-level summaries (rows/cols, top numeric stats)
        try:
            df = df  # type: ignore
            # Skip augmentation if the printable report already contains dataset-summary-like content
            skip_augmentation = False
            if printable_report:
                lower = printable_report.lower()
                indicators = [
                    "rows:", "columns:", "dataset summary", "top numeric", "cluster distribution", "anomaly distribution",
                    "anomaly distribution (isolationforest", "scheduled_quantity", "rows:"  # common tokens
                ]
                if any(tok in lower for tok in indicators):
                    skip_augmentation = True

            if not skip_augmentation:
                print("\n----- Dataset Summary -----\n")
            try:
                print(f"Rows: {df.shape[0]:,}")
                print(f"Columns: {df.shape[1]:,} ({', '.join(list(df.columns)[:10])}{'...' if df.shape[1] > 10 else ''})")
            except Exception:
                print(f"Dataframe present: type={type(df)}")

            # Numeric summary for top 3 numeric columns by variance
            try:
                numeric = df.select_dtypes(include=["number"]).copy()
                if not numeric.empty:
                    variances = numeric.var(numeric_only=True).sort_values(ascending=False)
                    topk = variances.head(3).index.tolist()
                    print("\nTop numeric column summaries:")
                    for col in topk:
                        s = numeric[col].dropna()
                        print(f"- {col}: count={s.count():,}, mean={s.mean():.2f}, std={s.std():.2f}, min={s.min():.2f}, 90th={s.quantile(0.9):.2f}, max={s.max():.2f}")
                else:
                    print("No numeric columns detected.")
            except Exception:
                print("Failed to compute numeric column summaries.")

            # If clustering or anomaly columns exist, print simple summaries
            try:
                if "cluster" in df.columns:
                    counts = df["cluster"].value_counts().to_dict()
                    print("\nCluster distribution:")
                    for k, v in sorted(counts.items()):
                        print(f"- cluster {k}: {v:,} rows")
                if "anomaly" in df.columns:
                    an_counts = df["anomaly"].value_counts().to_dict()
                    print("\nAnomaly distribution (IsolationForest label):")
                    for k, v in sorted(an_counts.items()):
                        print(f"- label {k}: {v:,} rows")
                # Top categorical column summaries (up to 2 columns)
                obj = df.select_dtypes(include=["object"]) if hasattr(df, "select_dtypes") else None
                if obj is not None and not obj.empty:
                    top_obj_cols = list(obj.columns)[:2]
                    print("\nTop categorical value counts:")
                    for col in top_obj_cols:
                        try:
                            vc = df[col].value_counts().head(5)
                            print(f"- {col}: {', '.join([f'{i} ({v})' for i, v in zip(vc.index.astype(str), vc.values)])}")
                        except Exception:
                            pass
            except Exception:
                print("Failed to compute cluster/anomaly summaries.")

        except NameError:
            # No dataframe available in this scope
            pass


def main():
    """Main entry point"""
    system = MultiAgentSystem()

    # Prompt user for their question/task
    print("Please enter your prompt/question for research and analysis:")
    user_input = input()
    system.run(user_input)


if __name__ == "__main__":
    main()
