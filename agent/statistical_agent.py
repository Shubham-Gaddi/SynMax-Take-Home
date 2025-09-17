
def statistical_analysis(json_llm, classification_output, dataframe=None):
    """
    Real statistical analysis using pandas. Computes quantiles and other statistics from the dataframe and returns plain text output.
    """
    import re
    import logging
    logger = logging.getLogger("statistical_agent")
    try:
        if dataframe is None:
            logger.error("No dataset provided. Cannot compute statistics.")
            return "No dataset provided. Cannot compute statistics."
        # Try to extract possible column names from the classification output and user query
        possible_columns = set()
        # Extract quoted or bracketed column names
        possible_columns.update(re.findall(r"['\"]([\w\s]+)['\"]|\[([\w\s]+)\]", classification_output))
        # Add all words longer than 3 chars that match dataframe columns
        for word in re.findall(r"\b\w{4,}\b", classification_output):
            possible_columns.add(word)
        # Flatten tuple results
        possible_columns = {item for sublist in possible_columns for item in (sublist if isinstance(sublist, tuple) else [sublist]) if item}
        import difflib
        # Fuzzy match to dataframe columns
        matched_column = None
        for col in dataframe.columns:
            for candidate in possible_columns:
                if col.lower().replace('_', '').replace(' ', '') == candidate.lower().replace('_', '').replace(' ', ''):
                    matched_column = col
                    break
            if matched_column:
                break
        if not matched_column:
            # Try partial/fuzzy match
            for col in dataframe.columns:
                for candidate in possible_columns:
                    if candidate.lower() in col.lower():
                        matched_column = col
                        break
                if matched_column:
                    break
        # If still not matched, try token-based fuzzy matching using difflib
        if not matched_column and classification_output:
            tokens = [t for t in re.findall(r"\b\w{3,}\b", classification_output.lower())]
            col_candidates = list(dataframe.columns)
            best = None
            best_score = 0.0
            for token in tokens:
                matches = difflib.get_close_matches(token, col_candidates, n=3, cutoff=0.6)
                for m in matches:
                    # simple score based on common substring length
                    score = len(set(token) & set(m.lower()))
                    if score > best_score:
                        best_score = score
                        best = m
            if best:
                matched_column = best
        if not matched_column:
            numeric_cols = dataframe.select_dtypes(include='number').columns.tolist()
            logger.error(f"No matching column found in dataset. Available columns: {', '.join(dataframe.columns)}")
            sample_cols = ', '.join(numeric_cols[:10]) if numeric_cols else 'None'
            return (
                f"No matching column found in dataset. Available columns: {', '.join(dataframe.columns)}.\n"
                f"Numeric columns available for statistics: {sample_cols}."
            )
        import logging
        logger = logging.getLogger("statistical_agent")
        # Ensure the column is numeric (coerce if needed)
        try:
            series = dataframe[matched_column]
            import pandas as pd
            numeric_series = pd.to_numeric(series, errors='coerce')
            non_na = numeric_series.dropna()
            if non_na.shape[0] < 2:
                # Try to find a numeric fallback using tokens from classification_output
                numeric_cols = dataframe.select_dtypes(include='number').columns.tolist()
                logger.info(f"Matched column '{matched_column}' not numeric enough; numeric columns available: {numeric_cols}")
                # Build tokens to match against numeric column names
                tokens = [t for t in re.findall(r"\b\w{3,}\b", classification_output.lower())]
                import difflib
                fallback = None
                best_score = 0.0
                for token in tokens:
                    matches = difflib.get_close_matches(token, numeric_cols, n=3, cutoff=0.1)
                    for m in matches:
                        # simple heuristic: prefer longer common substring
                        score = len(set(token) & set(m.lower()))
                        if score > best_score:
                            best_score = score
                            fallback = m
                if fallback is None and numeric_cols:
                    # choose the largest numeric column (most non-null values)
                    counts = {c: dataframe[c].notna().sum() for c in numeric_cols}
                    fallback = max(counts, key=counts.get)
                if fallback:
                    logger.info(f"Falling back to numeric column '{fallback}' for statistics")
                    matched_column = fallback
                    series = dataframe[matched_column]
                    numeric_series = pd.to_numeric(series, errors='coerce')
                    non_na = numeric_series.dropna()
                else:
                    logger.error(f"Matched column '{matched_column}' has insufficient numeric data for statistics and no numeric fallback found.")
                    return f"Matched column '{matched_column}' does not contain enough numeric data to compute statistics, and no numeric fallback was found."
            desc = non_na.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
            result = f"Statistics for column '{matched_column}':\n"
            # Use .get with defaults to avoid KeyError
            result += f"Count: {desc.get('count', 'N/A')}\nMean: {desc.get('mean', 'N/A')}\nStd: {desc.get('std', 'N/A')}\nMin: {desc.get('min', 'N/A')}\n25th percentile: {desc.get('25%', 'N/A')}\nMedian (50th): {desc.get('50%', 'N/A')}\n75th percentile: {desc.get('75%', 'N/A')}\nMax: {desc.get('max', 'N/A')}\n"
            if '90%' in desc:
                result += f"90th percentile: {desc.get('90%', 'N/A')}\n"
            return result.strip()
        except Exception as e:
            logger.error(f"Statistical agent compute error: {e}", exc_info=True)
            return f"Statistical agent failed while computing statistics: {e}"
    except Exception as e:
        logger.error(f"Statistical agent failed: {e}", exc_info=True)
        return f"Statistical agent failed: {e}"
