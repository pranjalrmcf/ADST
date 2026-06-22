"""
src/memory/semantic.py
----------------------
Semantic memory — ML best practices + reusable strategy templates.

Pre-seeded at startup with a curated knowledge base.
Enriched by the LearningAgent after each successful workflow
when experience_score >= min_experience_score.

Retrieval: any agent can query this collection to get contextually
relevant ML best practices for its current decision.
"""

from __future__ import annotations

import uuid
from typing import Any

from src.core.logging import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Seed knowledge base — deterministic, version-controlled ML best practices
# ---------------------------------------------------------------------------

SEED_KNOWLEDGE: list[dict[str, Any]] = [
    {
        "id": "k-imbalance-smote",
        "document": (
            "For binary classification with class imbalance ratio > 0.7, "
            "prefer class_weight='balanced' in tree-based models or apply SMOTE "
            "on the training fold only (never on validation). "
            "XGBoost scale_pos_weight = negative_count / positive_count is effective. "
            "Optimise recall or F2-score rather than accuracy."
        ),
        "metadata": {
            "category": "class_imbalance",
            "task_type": "classification",
            "applies_to": "xgboost,random_forest,logistic_regression",
        },
    },
    {
        "id": "k-leakage-temporal",
        "document": (
            "Temporal leakage occurs when future information leaks into training data. "
            "Always use time-based train/test splits for time-series data. "
            "Drop any column recorded after the prediction event. "
            "Beware of columns like 'days_since_event', 'status_final', 'outcome_date'."
        ),
        "metadata": {
            "category": "leakage",
            "task_type": "any",
            "applies_to": "all_models",
        },
    },
    {
        "id": "k-high-cardinality-encoding",
        "document": (
            "For categorical columns with > 50 unique values, prefer OrdinalEncoder "
            "or target encoding over OneHotEncoder to avoid dimensionality explosion. "
            "Tree-based models handle ordinal encoding well. "
            "For linear models, consider frequency encoding or embeddings."
        ),
        "metadata": {
            "category": "feature_engineering",
            "task_type": "any",
            "applies_to": "logistic_regression,xgboost,random_forest",
        },
    },
    {
        "id": "k-missing-imputation",
        "document": (
            "For numeric columns with < 5% missing: median imputation is safe. "
            "For > 20% missing: consider a missingness indicator feature. "
            "For categorical with missing: impute with most_frequent or add 'MISSING' category. "
            "Never impute target column — drop those rows."
        ),
        "metadata": {
            "category": "missing_values",
            "task_type": "any",
            "applies_to": "all_models",
        },
    },
    {
        "id": "k-xgboost-tuning",
        "document": (
            "XGBoost key hyperparameters: learning_rate (0.01–0.3, lower is better with more trees), "
            "max_depth (3–8 for most tasks), subsample (0.6–0.9), colsample_bytree (0.6–0.9). "
            "Use early stopping with a validation set. "
            "For large datasets (> 100K rows), use hist tree method."
        ),
        "metadata": {
            "category": "hyperparameter_tuning",
            "task_type": "any",
            "applies_to": "xgboost",
        },
    },
    {
        "id": "k-cross-validation",
        "document": (
            "Use stratified k-fold (k=5) for classification to preserve class distribution. "
            "Use standard k-fold for regression. "
            "For time-series: use TimeSeriesSplit. "
            "Report mean ± std of CV scores — high std indicates unstable model."
        ),
        "metadata": {
            "category": "model_evaluation",
            "task_type": "any",
            "applies_to": "all_models",
        },
    },
    {
        "id": "k-feature-importance",
        "document": (
            "Feature importance from tree models can be misleading for correlated features. "
            "Prefer permutation importance for final feature selection. "
            "SHAP values provide both global importance and per-prediction explanations. "
            "Remove features with zero permutation importance to reduce overfitting."
        ),
        "metadata": {
            "category": "feature_selection",
            "task_type": "any",
            "applies_to": "xgboost,random_forest",
        },
    },
    {
        "id": "k-regression-target-transform",
        "document": (
            "For regression with right-skewed targets (e.g. income, house prices): "
            "apply log1p transform to target before training, inverse-transform predictions. "
            "Check if residuals are normally distributed. "
            "Report RMSE on original scale for interpretability."
        ),
        "metadata": {
            "category": "regression_preprocessing",
            "task_type": "regression",
            "applies_to": "all_models",
        },
    },
    {
        "id": "k-credit-risk",
        "document": (
            "Credit risk / loan default datasets: high class imbalance typical (< 5% defaults). "
            "Optimise recall (sensitivity) per regulatory requirements. "
            "XGBoost with scale_pos_weight performs well. "
            "Key features: payment history, utilisation ratio, credit age, inquiry count. "
            "Always check for data leakage from post-approval fields."
        ),
        "metadata": {
            "category": "domain_knowledge",
            "task_type": "classification",
            "applies_to": "credit_risk,loan_default,fraud",
        },
    },
    {
        "id": "k-churn-prediction",
        "document": (
            "Customer churn datasets: optimise F1 or recall depending on retention cost. "
            "Recency, frequency, monetary (RFM) features are typically strong predictors. "
            "Class imbalance: use class_weight='balanced'. "
            "Beware of 'last_activity_date' — may be measured after churn event (leakage)."
        ),
        "metadata": {
            "category": "domain_knowledge",
            "task_type": "classification",
            "applies_to": "churn,retention,subscription",
        },
    },
]


class SemanticMemory:
    """
    Wraps the Memory MCP server for semantic (knowledge) storage.
    Seeds the collection on first call if empty.
    """

    def __init__(self, mcp: Any, settings: Any) -> None:
        self.mcp        = mcp
        self.collection = settings.memory.semantic_collection
        self._seeded    = False

    async def ensure_seeded(self) -> None:
        """Seed the knowledge base if the collection is empty."""
        if self._seeded:
            return

        count_result = await self.mcp.call_tool(
            "memory", "count_documents",
            collection=self.collection,
        )
        count = count_result.get("count", 0)

        if count == 0:
            log.info("semantic.seeding", n=len(SEED_KNOWLEDGE))
            for item in SEED_KNOWLEDGE:
                await self.mcp.call_tool(
                    "memory", "store_memory",
                    collection=self.collection,
                    document=item["document"],
                    metadata=item["metadata"],
                    id=item["id"],
                )
            log.info("semantic.seeded", n=len(SEED_KNOWLEDGE))
        else:
            log.debug("semantic.already_seeded", count=count)

        self._seeded = True

    async def retrieve(
        self,
        query: str,
        k: int = 3,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant ML best practices for a given query.

        Parameters
        ----------
        query       Free-text query (e.g. "handle class imbalance for XGBoost").
        k           Number of results.
        category    Optional filter: "leakage" | "feature_engineering" | etc.
        """
        await self.ensure_seeded()
        filters = {"category": category} if category else None
        return await self.mcp.call_tool(
            "memory", "retrieve_similar",
            collection=self.collection,
            query=query,
            k=k,
            filters=filters,
        )

    async def store_strategy_template(
        self,
        template_name: str,
        document: str,
        metadata: dict[str, Any],
    ) -> str:
        """Store a reusable strategy template discovered via experience replay."""
        template_id = f"template-{uuid.uuid4().hex[:8]}"
        metadata["category"] = "strategy_template"
        metadata["template_name"] = template_name
        result = await self.mcp.call_tool(
            "memory", "store_memory",
            collection=self.collection,
            document=document,
            metadata=metadata,
            id=template_id,
        )
        log.info("semantic.template_stored", name=template_name, id=template_id)
        return template_id
