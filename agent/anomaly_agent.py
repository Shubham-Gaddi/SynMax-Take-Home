def anomaly_detect(json_llm, classification_output, dataframe=None):
    """
    Anomaly detection agent — default fast method: Z-score per numeric column.
    Falls back to IsolationForest when `classification_output` requests it or when Z-score can't be applied.

    Returns a plain-text summary and annotates `dataframe['anomaly']` with 'anomaly'/'normal'.
    """
    import logging
    logger = logging.getLogger("anomaly_agent")
    try:
        if dataframe is None:
            logger.error("No dataset provided. Cannot perform anomaly detection.")
            return "No dataset provided. Cannot perform anomaly detection."

        # Detect numeric columns
        num_cols = dataframe.select_dtypes(include='number').columns.tolist()
        if not num_cols:
            logger.error("No numerical columns found for anomaly detection.")
            return "No numerical columns found for anomaly detection."

        # Decide method: default to zscore, allow override if classification_output requests IsolationForest
        method = 'zscore'
        try:
            if isinstance(classification_output, str) and 'isolation' in classification_output.lower():
                method = 'isolation'
            elif isinstance(classification_output, dict) and 'method' in classification_output:
                if 'isolation' in str(classification_output.get('method', '')).lower():
                    method = 'isolation'
        except Exception:
            pass

        # Z-score method (fast)
        if method == 'zscore':
            try:
                import numpy as np
                df_num = dataframe[num_cols]
                # Compute z-scores by column (skip constant columns)
                means = df_num.mean(numeric_only=True)
                stds = df_num.std(numeric_only=True)
                z_threshold = 3.0
                # Initialize anomaly column
                dataframe['anomaly'] = 'normal'
                # For large datasets, operate in chunks to save memory
                idxs = []
                for col in num_cols:
                    if stds.get(col, 0) == 0 or np.isnan(stds.get(col, 0)):
                        continue
                    z = (df_num[col] - means[col]) / stds[col]
                    col_anom_idx = z[ z.abs() > z_threshold ].index
                    idxs.extend(col_anom_idx.tolist())
                if idxs:
                    # Mark anomalies (unique indices)
                    unique_idxs = sorted(set(idxs))
                    dataframe.loc[unique_idxs, 'anomaly'] = 'anomaly'
                    n_anomaly = len(unique_idxs)
                else:
                    n_anomaly = 0
                n_normal = int(dataframe.shape[0] - n_anomaly)
                return f"Anomaly detection (Z-score, threshold={z_threshold}): {n_anomaly} anomalies, {n_normal} normal records."
            except Exception as e:
                logger.warning(f"Z-score anomaly detection failed, will try IsolationForest: {e}")
                method = 'isolation'

        # IsolationForest fallback / explicit selection
        if method == 'isolation':
            try:
                from sklearn.ensemble import IsolationForest
                X = dataframe[num_cols].dropna()
                if len(X) < 2:
                    logger.error("Not enough data for anomaly detection.")
                    return "Not enough data for anomaly detection."
                iso = IsolationForest(contamination=0.05, random_state=42)
                preds = iso.fit_predict(X)
                dataframe['anomaly'] = 'normal'
                dataframe.loc[X.index, 'anomaly'] = ['anomaly' if p == -1 else 'normal' for p in preds]
                n_anomaly = int((preds == -1).sum())
                n_normal = int((preds == 1).sum())
                return f"Anomaly detection (IsolationForest): {n_anomaly} anomalies, {n_normal} normal records."
            except Exception as e:
                logger.error(f"Anomaly agent failed: {e}", exc_info=True)
                return f"Anomaly agent failed: {e}"

        # Fallback (shouldn't reach)
        return "Anomaly detection could not be completed."
    except Exception as e:
        logger.error(f"Anomaly agent failed: {e}", exc_info=True)
        return f"Anomaly agent failed: {e}"
