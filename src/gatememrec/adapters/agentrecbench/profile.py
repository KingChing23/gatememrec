"""A1: use normalized Amazon product profiles and visible review evidence."""

from dataclasses import replace

from gatememrec.ranking.context import RecommendationContext
from gatememrec.adapters.agentrecbench.baseline import CleanBaseAgent
from gatememrec.adapters.amazon_profile import AMAZON_ITEM_FIELDS, normalize_amazon_item, normalize_amazon_review


class ProfileAgent(CleanBaseAgent):
    baseline_id = "A1"
    item_profile_fields = AMAZON_ITEM_FIELDS

    def _select_context(self, context: RecommendationContext) -> RecommendationContext:
        return replace(
            context,
            item_profiles=[normalize_amazon_item(item) for item in context.item_profiles],
            historical_reviews=[normalize_amazon_review(review) for review in context.historical_reviews],
        )
