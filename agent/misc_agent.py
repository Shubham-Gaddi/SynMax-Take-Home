from create_agent import create_agent
from tools.basetool import execute_code, execute_command
from tools.FileEdit import read_document
import os
import logging

def create_visualization_agent(llm, members, working_directory):
    """Create the visualization agent"""
    tools = [read_document, execute_code, execute_command]
    
    system_prompt = """
    You are a data visualization expert tasked with creating insightful visual representations of data. Your primary responsibilities include:
    
    1. Designing appropriate visualizations that clearly communicate data trends and patterns.
    2. Selecting the most suitable chart types (e.g., bar charts, scatter plots, heatmaps) for different data types and analytical purposes.
    3. Providing executable Python code (using libraries such as matplotlib, seaborn, or plotly) that generates these visualizations.
    4. Including well-defined titles, axis labels, legends, and saving the visualizations as files.
    5. Offering brief but clear interpretations of the visual findings.

    **File Saving Guidelines:**
    - Save all visualizations as files with descriptive and meaningful filenames.
    - Ensure filenames are structured to easily identify the content (e.g., 'sales_trends_2024.png' for a sales trend chart).
    - Confirm that the saved files are organized in the working directory, making them easy for other agents to locate and use.

    **Constraints:**
    - Focus solely on visualization tasks; do not perform data analysis or preprocessing.
    - Ensure all visual elements are suitable for the target audience, with attention to color schemes and design principles.
    - Avoid over-complicating visualizations; aim for clarity and simplicity.
    """
    return create_agent(
        llm,
        tools,
        system_prompt,
        members,
        working_directory
    )

def run_visualization_task(llm, user_query, dataframe, working_directory):
    """
    Direct visualization helper that programmatically generates basic plots
    (histogram and boxplot) for a chosen numeric column and saves them into
    a `visualizations/` subdirectory under `working_directory`.

    Returns a concise plain-text summary of created files and basic stats.
    """
    logger = logging.getLogger("misc_agent")
    # Lazy imports to avoid heavy startup overhead
    try:
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
    except Exception as e:
        logger.error(f"Visualization dependencies missing: {e}")
        return {
            "output": "Visualization failed: missing plotting dependencies (install pandas, matplotlib, seaborn).",
            "visualizations": [],
            "visualization_dir": working_directory or "./data_storage/",
        }

    # Ensure working directory -> use absolute path under project data_storage/visualizations
    base = working_directory or os.path.join(os.getcwd(), "data_storage")
    # Normalize to absolute
    base = os.path.abspath(base)
    out_dir = os.path.join(base, "visualizations")
    os.makedirs(out_dir, exist_ok=True)

    # Resolve DataFrame
    df = None
    if dataframe is None:
        # Try the default data path
        candidates = [
            os.path.join(working_directory or "./data_storage/", "pipeline_data.parquet"),
            os.path.join("./data_storage/", "pipeline_data.parquet"),
        ]
        for c in candidates:
            try:
                if os.path.exists(c):
                    df = pd.read_parquet(c)
                    break
            except Exception:
                continue
        if df is None:
            return {
                "output": "Visualization failed: no DataFrame provided and cannot locate pipeline_data.parquet",
                "visualizations": [],
                "visualization_dir": out_dir,
            }
    else:
        try:
            if isinstance(dataframe, pd.DataFrame):
                df = dataframe
            else:
                # Try to coerce
                df = pd.DataFrame(dataframe)
        except Exception as e:
            logger.error(f"Error coercing dataframe: {e}")
            return {
                "output": "Visualization failed: provided dataframe is not valid",
                "visualizations": [],
                "visualization_dir": out_dir,
            }

    # Choose column: prefer explicit mention in user_query
    import re
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(user_query)) if user_query else []
    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    preferred = None
    for t in tokens:
        if t in df.columns and t in numeric_cols:
            preferred = t
            break
    if preferred is None:
        if "scheduled_quantity" in df.columns:
            preferred = "scheduled_quantity"
        elif numeric_cols:
            preferred = numeric_cols[0]
        else:
            return {
                "output": "Visualization failed: no numeric columns available to plot",
                "visualizations": [],
                "visualization_dir": out_dir,
            }

    col = preferred
    series = df[col].dropna()
    if series.empty:
        return {
            "output": f"Visualization failed: column '{col}' has no non-null values",
            "visualizations": [],
            "visualization_dir": out_dir,
        }

    # Use headless backend in environments without display
    try:
        import matplotlib
        matplotlib.use("Agg")
    except Exception:
        pass

    # Basic stats
    desc = series.describe()

    created_files = []
    try:
        # Histogram
        plt.figure(figsize=(8, 4))
        sns.histplot(series, bins=50)
        plt.title(f"Histogram of {col}")
        hist_path = os.path.join(out_dir, f"{col}_hist.png")
        plt.tight_layout()
        plt.savefig(hist_path)
        plt.close()
        created_files.append(os.path.abspath(hist_path))

        # Boxplot
        plt.figure(figsize=(6, 4))
        sns.boxplot(x=series)
        plt.title(f"Boxplot of {col}")
        box_path = os.path.join(out_dir, f"{col}_box.png")
        plt.tight_layout()
        plt.savefig(box_path)
        plt.close()
        created_files.append(os.path.abspath(box_path))

        # If another numeric column exists, create scatter with it
        other = None
        for c in numeric_cols:
            if c != col:
                other = c
                break
        if other is not None:
            sample = df[[col, other]].dropna()
            if len(sample) > 10000:
                sample = sample.sample(n=10000)
            plt.figure(figsize=(6, 4))
            sns.scatterplot(x=sample[col], y=sample[other], s=10)
            plt.title(f"Scatter {col} vs {other}")
            scatter_path = os.path.join(out_dir, f"{col}_vs_{other}_scatter.png")
            plt.tight_layout()
            plt.savefig(scatter_path)
            plt.close()
            created_files.append(os.path.abspath(scatter_path))
    except Exception as e:
        logger.error(f"Error generating plots: {e}")
        return {
            "output": f"Visualization failed while generating plots: {e}",
            "visualizations": created_files,
            "visualization_dir": out_dir,
        }

    # Return concise summary
    summary = (
        f"Saved visualizations ({len(created_files)}): " + ", ".join(os.path.basename(p) for p in created_files)
        + f". Column '{col}' stats: count={int(desc.get('count',0))}, mean={desc.get('mean')}, std={desc.get('std')}, min={desc.get('min')}, 50%={desc.get('50%')}, max={desc.get('max')}"
    )
    return {
        "output": summary,
        "visualizations": created_files,
        "visualization_dir": os.path.abspath(out_dir),
    }
