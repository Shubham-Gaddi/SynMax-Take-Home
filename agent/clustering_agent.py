def cluster_data(json_llm, classification_output, dataframe=None):
    """
    Real clustering using sklearn KMeans. Returns plain text summary of clusters.
    """
    import re
    import logging
    logger = logging.getLogger("clustering_agent")
    try:
        if dataframe is None:
            logger.error("No dataset provided. Cannot perform clustering.")
            return "No dataset provided. Cannot perform clustering."
        # Try to extract numerical columns
        num_cols = dataframe.select_dtypes(include='number').columns.tolist()
        if not num_cols:
            logger.error("No numerical columns found for clustering.")
            return "No numerical columns found for clustering."
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        import numpy as np
        X = dataframe[num_cols].dropna()
        if len(X) < 2:
            logger.error("Not enough data for clustering.")
            return "Not enough data for clustering."

        # For large datasets, sample to compute silhouette scores efficiently
        max_sample = 10000
        if len(X) > max_sample:
            sample = X.sample(n=max_sample, random_state=42)
        else:
            sample = X

        best_k = 2
        best_score = -1
        for k in range(2, min(7, len(sample))):
            try:
                km = KMeans(n_clusters=k, random_state=42)
                labels_sample = km.fit_predict(sample)
                if len(set(labels_sample)) == 1:
                    continue
                score = silhouette_score(sample, labels_sample)
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception:
                continue

        try:
            kmeans = KMeans(n_clusters=best_k, random_state=42)
            labels = kmeans.fit_predict(X)
            dataframe['cluster'] = np.nan
            dataframe.loc[X.index, 'cluster'] = labels
            summary = []
            for i in range(best_k):
                cluster_size = (labels == i).sum()
                means = X[labels == i].mean().to_dict()
                summary.append(f"Cluster {i}: size={cluster_size}, means={means}")
            return f"Clustering result (KMeans, k={best_k}):\n" + "\n".join(summary)
        except Exception as e:
            logger.error(f"Clustering agent failed: {e}", exc_info=True)
            return f"Clustering agent failed: {e}"
    except Exception as e:
        logger.error(f"Clustering agent failed: {e}", exc_info=True)
        return f"Clustering agent failed: {e}"
