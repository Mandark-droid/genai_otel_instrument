"""Module for calculating estimated costs of LLM API calls."""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Sentinel distinguishing "not cached yet" from a cached None result, so that
# negative lookups (unknown/internal models) are memoized too.
_MISS = object()


def _matches_on_token_boundary(haystack: str, needle: str) -> bool:
    """Return True if ``needle`` occurs in ``haystack`` without splitting a token.

    Model ids are sequences of tokens separated by '-', '.', '/', ':' or '_'.
    Plain containment treats every position as a candidate, so a short token
    matches in the middle of an unrelated word and silently bills another
    model's price:

        "o1"   is inside "sa-o1-0k"  -> Sao10K finetunes billed at o1's $15/1M
        "mini" is inside "ge-mini"   -> every Gemini id read as a 0.02B model
        "auto" is inside "nova-2-automotive"
        "gpt-5" is inside "openai-gpt-52"

    A match therefore has to be flanked by a separator or the string edge. When
    the needle's own first/last character is already a separator it supplies the
    boundary itself, so only alphanumeric edges impose the requirement.

    Both scans stay on the resolution hot path, but the cheap ``in`` test
    short-circuits first and results are memoized per model name.
    """
    if not needle:
        return False
    needs_left = needle[0].isalnum()
    needs_right = needle[-1].isalnum()
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        left_ok = not needs_left or start == 0 or not haystack[start - 1].isalnum()
        right_ok = not needs_right or end == len(haystack) or not haystack[end].isalnum()
        if left_ok and right_ok:
            return True
        start = haystack.find(needle, start + 1)
    return False


def _boundary_match_ends(haystack: str, needle: str):
    """Yield the end index of every occurrence of ``needle`` on token boundaries.

    Same boundary rule as :func:`_matches_on_token_boundary`, but every
    occurrence is reported, because the text after a key decides whether the
    key may price the name (see :func:`_remainder_rank`).
    """
    if not needle:
        return
    needs_left = needle[0].isalnum()
    needs_right = needle[-1].isalnum()
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        left_ok = not needs_left or start == 0 or not haystack[start - 1].isalnum()
        right_ok = not needs_right or end == len(haystack) or not haystack[end].isalnum()
        if left_ok and right_ok:
            yield end
        start = haystack.find(needle, start + 1)


# --- What may follow a key and still name the same model -------------------------------
# A key found inside a longer model name prices that name only if the text after it does
# not name a different model. Without this rule the longest contained key won outright,
# so a new model silently billed its predecessor's price ("mistral-large-4" as
# "mistral-large", about 3x) and a longer provider-prefixed key of an OLDER model beat
# the newer model's own key ("anthropic.claude-opus-5-5" as "anthropic.claude-opus-5").
# An unknown model is reported as unpriced instead, which a screen can show as such.

#: A remainder made only of these leaves the same model and price: a dated or numbered
#: snapshot (-20260928, -2024-08-06, -08-2025, -002, -250612), a Bedrock version (-v1:0),
#: a Vertex tag (@default, @20251101), a client label ([1m]), -latest / :latest,
#: -preview, -exp, -instruct / -chat / -it, and quantisation tags.
_SAME_MODEL_SUFFIX = re.compile(
    r"^(?:"
    r"[-_@](?:\d{8}|\d{4}-\d{2}-\d{2}|\d{2}-\d{4}|\d{3}|\d{6})(?!\d)"
    r"|-v\d+(?::\d+)?"
    r"|@[a-z0-9._-]+"
    r"|\[[^\]]+\]"
    r"|[-:]latest|-preview|-exp(?:erimental)?"
    r"|-(?:instruct|chat|it)"
    r"|-(?:fp8|bf16|fp16|int4|int8|awq|gptq|gguf|mlx)"
    r")+$"
)
#: A remainder that starts a new version: "-4", ".1-pro", "-5". Not a size tag ("-17b").
_VERSION_CONTINUATION = re.compile(r"^[-.]\d{1,2}(?![\da-z])")
#: ...except a single patch number after a key that already ends in two numeric parts:
#: "mistral-large-4-0" + "-8" is Mistral Large 4.0.8, the same model.
_PATCH_RELEASE = re.compile(r"^[-.]\d{1,2}$")
_ENDS_IN_TWO_NUMBERS = re.compile(r"\d+(?:[-.]\d+)+$")
#: A 4-digit release tag ("-2512", "-0731", "-1017") names a different release: Mistral
#: uses them for new versions at new prices, and resellers publish their own prices under
#: them. An ISO date ("-2024-08-06") is not one.
_RELEASE_TAG = re.compile(r"^[-_]\d{4}(?!\d)(?!-\d{2}-\d{2})")
#: In the chat section, a remainder naming another modality is never a text model's price.
_OTHER_MODALITY = re.compile(
    r"(?:^|[-.:_/])(?:image|images|tts|audio|realtime|transcribe|transcription|"
    r"embed|embedding|embeddings|live|speech|voice)(?![a-z])"
)


def _remainder_rank(key: str, remainder: str, refuse_other_modality: bool) -> Optional[int]:
    """How well ``key`` prices a name it is followed by ``remainder`` in.

    0 - nothing follows the key (it ends the name; a route prefix may precede it);
    1 - only a same-model suffix follows;
    2 - some other remainder follows that does not name another model;
    None - the remainder names another version, release or modality, so the key
    must not price the name.
    """
    if not remainder:
        return 0
    if _SAME_MODEL_SUFFIX.match(remainder):
        return 1
    if _VERSION_CONTINUATION.match(remainder) and not (
        _ENDS_IN_TWO_NUMBERS.search(key) and _PATCH_RELEASE.match(remainder)
    ):
        return None
    if _RELEASE_TAG.match(remainder):
        return None
    if refuse_other_modality and _OTHER_MODALITY.search(remainder):
        return None
    return 2


class CostCalculator:
    """Calculate estimated costs for LLM API calls based on loaded pricing data."""

    DEFAULT_PRICING_FILE = "llm_pricing.json"
    # Top-level key holding deprecation metadata. Keyed by pricing key, so it
    # spans every category - including ones whose values are bare scalars and
    # therefore cannot carry an inline flag.
    DEPRECATED_KEY = "deprecated"
    # Records when a price was last confirmed against the vendor's own page,
    # keyed by pricing key. Absence means "never verified here", not "correct" -
    # most entries are inherited from an upstream aggregate.
    PRICES_CHECKED_KEY = "prices_checked"
    # Metadata registries, not pricing categories. Kept out of the model index so
    # a call_type matching one of these names cannot resolve against it.
    METADATA_KEYS = frozenset({DEPRECATED_KEY, PRICES_CHECKED_KEY})
    # Pricing sections a GENAI_CUSTOM_PRICING_JSON may add to.
    CUSTOM_PRICING_CATEGORIES = ("chat", "embeddings", "images", "audio", "decision")
    # Decision models are priced from this section ONLY. A model missing from it is
    # unpriced, never priced as chat: gpt-6-luna the decision model bills input only,
    # while gpt-6-luna the chat model bills output at $0.50/1M.
    DECISION_SECTION = "decision"
    # Vendor prefixes a gateway puts in front of a decision model's own id
    # ("liquid/d1"). Only these are stripped: a community checkpoint such as
    # "autotrust/JEV-27B" is self-hosted weights, not the vendor's billed service.
    DECISION_VENDOR_PREFIXES = ("openai/", "liquid/", "liquidai/", "typesafe/")

    def __init__(self, custom_pricing_json: Optional[str] = None):
        """Initializes the CostCalculator by loading pricing data from a JSON file.

        Args:
            custom_pricing_json: Optional JSON string with custom model pricing.
                Format: {"chat": {"model-name": {"promptPrice": 0.001, "completionPrice": 0.002}}}
                Custom prices will be merged with default pricing, with custom taking precedence.
        """
        # Precomputed lookup structures (rebuilt whenever pricing_data is set):
        #   _exact_index[category]  = {lowercased_key: original_key}
        #   _substr_index[category] = [(lowercased_key, original_key), ...] longest-first
        # plus per-model memoization caches for name resolution and chat pricing.
        self._exact_index: Dict[str, Dict[str, str]] = {}
        self._substr_index: Dict[str, List[Tuple[str, str]]] = {}
        self._key_order: Dict[str, Dict[str, int]] = {}
        self._first_key: Dict[str, Dict[str, str]] = {}
        self._indexed_counts: Dict[str, int] = {}
        self._norm_cache: Dict[Tuple[str, str], Optional[str]] = {}
        self._chat_pricing_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        self._pricing_data: Dict[str, Any] = {}
        self._load_pricing()
        self._build_indices()
        if custom_pricing_json:
            self._merge_custom_pricing(custom_pricing_json)

    @property
    def pricing_data(self) -> Dict[str, Any]:
        """The pricing table.

        Reassigning it (``calculator.pricing_data = {...}``) rebuilds the lookup
        indices and clears the memo caches, so code and tests that swap in a
        different pricing dict stay consistent. In-place mutation of the returned
        dict does NOT rebuild indices; callers doing that should call
        :meth:`_build_indices` themselves (as :meth:`_merge_custom_pricing` does).
        """
        return self._pricing_data

    @pricing_data.setter
    def pricing_data(self, value: Dict[str, Any]) -> None:
        self._pricing_data = value if isinstance(value, dict) else {}
        # During __init__ the index attributes are created before this setter is
        # first driven by _load_pricing, so rebuild eagerly on every reassignment.
        if hasattr(self, "_exact_index"):
            self._build_indices()

    def _build_indices(self) -> None:
        """Precompute lowercase exact-match and length-sorted substring indices
        for each pricing category and clear the per-model memo caches.

        Called once after loading and again whenever custom pricing is merged.
        This turns per-call model resolution from an O(n) scan plus a per-call
        ``sorted()`` over all keys into an O(1) dict hit (exact) or a single
        precomputed longest-first pass (substring), memoized per model name.
        """
        self._exact_index = {}
        self._substr_index = {}
        self._key_order = {}
        self._first_key = {}
        self._indexed_counts = {}
        self._norm_cache = {}
        self._chat_pricing_cache = {}
        for category, models in self.pricing_data.items():
            if not isinstance(models, dict):
                continue
            # "deprecated" is a metadata registry keyed by pricing key, not a
            # pricing category. Indexing it would let a call_type of "deprecated"
            # resolve model names against it.
            if category in self.METADATA_KEYS:
                continue
            lowered = [(str(k).lower(), k) for k in models]
            self._exact_index[category] = {lk: k for lk, k in lowered}
            # Longest keys first so a substring match prefers the most specific model.
            self._substr_index[category] = sorted(lowered, key=lambda t: len(t[0]), reverse=True)
            # Position in that order, and the first original key per lowercase key,
            # so the span lookup in _resolve_model_key ranks exactly as the scan does.
            order: Dict[str, int] = {}
            first: Dict[str, str] = {}
            for idx, (lk, k) in enumerate(self._substr_index[category]):
                order.setdefault(lk, idx)
                first.setdefault(lk, k)
            self._key_order[category] = order
            self._first_key[category] = first
            # Record the source dict size, not the index size. Keys that differ
            # only by case collapse into one exact-index entry, so the two
            # counts are not interchangeable - see _resolve_model_key.
            self._indexed_counts[category] = len(models)

    def _load_pricing(self):
        """Load pricing data from the JSON configuration file."""
        try:
            try:
                from importlib.resources import files

                pricing_file = files("genai_otel").joinpath(self.DEFAULT_PRICING_FILE)
                data = json.loads(pricing_file.read_text(encoding="utf-8"))
            except (ImportError, AttributeError):
                try:
                    import importlib_resources

                    pricing_file = importlib_resources.files("genai_otel").joinpath(
                        self.DEFAULT_PRICING_FILE
                    )
                    data = json.loads(pricing_file.read_text(encoding="utf-8"))
                except ImportError:
                    import pkg_resources

                    pricing_file_path = pkg_resources.resource_filename(
                        "genai_otel", self.DEFAULT_PRICING_FILE
                    )
                    with open(pricing_file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)

            if isinstance(data, dict):
                self.pricing_data = data
                logger.info("Successfully loaded pricing data.")
            else:
                logger.error("Invalid format in pricing file. Root element is not a dictionary.")
        except FileNotFoundError:
            logger.warning(
                "Pricing file '%s' not found. Cost tracking will be disabled.",
                self.DEFAULT_PRICING_FILE,
            )
        except json.JSONDecodeError as e:
            logger.error(
                "Failed to decode JSON from pricing file: %s. Cost tracking will be disabled.", e
            )
        except Exception as e:
            logger.error("An unexpected error occurred while loading pricing: %s", e, exc_info=True)

    def _merge_custom_pricing(self, custom_pricing_json: str):
        """Merge custom pricing from JSON string into existing pricing data.

        Args:
            custom_pricing_json: JSON string with custom model pricing.
                Format: {"chat": {"model-name": {"promptPrice": 0.001, "completionPrice": 0.002}}}
        """
        try:
            custom_pricing = json.loads(custom_pricing_json)

            if not isinstance(custom_pricing, dict):
                logger.error(
                    "Custom pricing must be a JSON object/dict. Got: %s",
                    type(custom_pricing).__name__,
                )
                return

            # Merge custom pricing into each category. "decision" lets an operator
            # price an on-prem decision model per input token; nothing else will.
            for category, models in custom_pricing.items():
                if category not in self.CUSTOM_PRICING_CATEGORIES:
                    logger.warning(
                        "Unknown pricing category '%s' in custom pricing. Valid categories: %s",
                        category,
                        ", ".join(self.CUSTOM_PRICING_CATEGORIES),
                    )
                    continue

                if not isinstance(models, dict):
                    logger.error(
                        "Custom pricing for category '%s' must be a dict. Got: %s",
                        category,
                        type(models).__name__,
                    )
                    continue

                # Initialize category if it doesn't exist
                if category not in self.pricing_data:
                    self.pricing_data[category] = {}

                # Merge models into the category
                for model_name, pricing in models.items():
                    self.pricing_data[category][model_name] = pricing
                    logger.info(
                        "Added custom pricing for %s model '%s': %s",
                        category,
                        model_name,
                        pricing,
                    )

            # Rebuild lookup indices and drop memo caches so merged pricing is visible.
            self._build_indices()

        except json.JSONDecodeError as e:
            logger.error(
                "Failed to decode custom pricing JSON: %s. Custom pricing will be ignored.", e
            )
        except Exception as e:
            logger.error(
                "An unexpected error occurred while merging custom pricing: %s", e, exc_info=True
            )

    def calculate_cost(
        self,
        model: str,
        usage: Dict[str, Any],
        call_type: str,
    ) -> float:
        """Calculate cost in USD for a request based on model, usage, and call type.

        Note: For chat requests, use calculate_granular_cost() to get prompt/completion/reasoning/cache breakdown.
        This method returns total cost for backwards compatibility.
        """
        if not self.pricing_data:
            return 0.0

        if call_type == "chat":
            return self._calculate_chat_cost(model, usage)
        if call_type == "embedding":
            return self._calculate_embedding_cost(model, usage)
        if call_type == "image":
            return self._calculate_image_cost(model, usage)
        if call_type == "audio":
            return self._calculate_audio_cost(model, usage)
        if call_type == "speech_to_text":
            # Some STT vendors bill by audio duration, while older integrations
            # provide token usage against the speech_to_text table. Preserve both
            # representations and route duration-based usage to the unit-aware
            # audio price table.
            if "seconds" in usage:
                return self._calculate_audio_cost(model, usage)
            return self._calculate_speech_to_text_cost(model, usage)
        if call_type == "decision":
            return self._calculate_decision_cost(model, usage)

        logger.warning("Unknown call type '%s' for cost calculation.", call_type)
        return 0.0

    def calculate_granular_cost(
        self,
        model: str,
        usage: Dict[str, Any],
        call_type: str,
    ) -> Dict[str, float]:
        """Calculate granular cost breakdown for a request.

        Returns a dictionary with:
        - total: Total cost
        - prompt: Prompt tokens cost
        - completion: Completion tokens cost
        - reasoning: Reasoning tokens cost (OpenAI o1 models)
        - cache_read: Cached input cost, at the row's cache-read price
        - cache_write: Cache write cost, at the row's cache-write price

        ``prompt`` covers only the input not billed under ``cache_read`` or
        ``cache_write``; see :meth:`_calculate_chat_cost_granular`.
        """
        if not self.pricing_data:
            return {
                "total": 0.0,
                "prompt": 0.0,
                "completion": 0.0,
                "reasoning": 0.0,
                "cache_read": 0.0,
                "cache_write": 0.0,
            }

        if call_type == "chat":
            return self._calculate_chat_cost_granular(model, usage)

        # For non-chat requests, only return total cost
        total_cost = self.calculate_cost(model, usage, call_type)
        return {
            "total": total_cost,
            "prompt": 0.0,
            "completion": 0.0,
            "reasoning": 0.0,
            "cache_read": 0.0,
            "cache_write": 0.0,
        }

    def _calculate_chat_cost(self, model: str, usage: Dict[str, int]) -> float:
        """Calculate cost for chat models."""
        granular = self._calculate_chat_cost_granular(model, usage)
        return granular["total"]

    CALL_TYPE_SECTION = {
        "chat": "chat",
        "embedding": "embeddings",
        "image": "images",
        "audio": "audio",
        "speech_to_text": "speech_to_text",
        "decision": DECISION_SECTION,
    }

    def _section_for(self, call_type: str) -> str:
        """The pricing section a call type is priced from.

        Call types are singular, sections plural. Looking the call type up as a section
        sent every embedding and image call to the CHAT table: dall-e-3 read "unpriced"
        and text-embedding-3-small "estimated" although both are priced.
        """
        category = self.CALL_TYPE_SECTION.get(call_type, call_type)
        if category == self.DECISION_SECTION:
            # Never the chat table, even when no decision section is loaded.
            return category
        return category if category in self.pricing_data else "chat"

    def pricing_source(self, model: str, call_type: str = "chat") -> str:
        """Report where this model's price came from.

        A cost of 0.0 is ambiguous on its own: it means either "this call really
        was free" or "no price could be found". Callers that record cost should
        record this alongside it so the two are distinguishable downstream - a
        zero that is actually an unpriced model must not be summed into a spend
        figure as though it were free.

        Returns:
            ``"table"``     - matched an entry in the pricing file.
            ``"estimated"`` - no entry; price inferred from the parameter count
                              in the model name via the local-model size tier.
                              Indicative only, not a billable figure.
            ``"unpriced"``  - no price could be determined; cost will be 0.0.
        """
        category = self._section_for(call_type)
        if self._normalize_model_name(model, category):
            return "table"
        if category == "chat" and self._extract_param_count_from_model_name(model) is not None:
            return "estimated"
        return "unpriced"

    def price_checked(self, model: str, call_type: str = "chat") -> Optional[str]:
        """Return the ISO date this model's price was last confirmed, or None.

        Confirmed means someone opened the vendor's own pricing page and read the
        number. It is not the same as "correct": most of the table is inherited
        from an upstream aggregate, which is a reasonable starting point and a
        poor source of truth. Auditing this week found rates that were stale by a
        full model generation, transposed between tiers, and off by 2.5x - none of
        which looked wrong in the file.

        None therefore means "never verified here", not "suspect". It is the
        honest default for an inherited number.
        """
        registry = self.pricing_data.get(self.PRICES_CHECKED_KEY)
        if not isinstance(registry, dict) or not registry:
            return None
        category = self._section_for(call_type)
        key = self._normalize_model_name(model, category)
        if key and key in registry:
            return registry[key]
        for other in ("chat", "audio", "embeddings", "images", "speech_to_text"):
            if other == category or other not in self.pricing_data:
                continue
            key = self._normalize_model_name(model, other)
            if key and key in registry:
                return registry[key]
        return None

    def stale_prices(self, older_than_days: int = 180, include_unverified: bool = True):
        """List pricing keys due a re-check, newest-verified last.

        Turns the audit from a manual sweep into a query. Returns
        ``(pricing_key, iso_date_or_None)`` pairs: entries verified longer ago
        than ``older_than_days``, plus - unless disabled - every entry that has
        never been verified at all.

        The unverified set is the large one, and deliberately so. Reporting only
        aged entries would imply the rest are fine, when in practice most have
        simply never been looked at.
        """
        from datetime import date, timedelta

        registry = self.pricing_data.get(self.PRICES_CHECKED_KEY) or {}
        cutoff = date.today() - timedelta(days=older_than_days)
        out = []
        for category, models in self.pricing_data.items():
            if category in self.METADATA_KEYS or not isinstance(models, dict):
                continue
            for key in models:
                stamped = registry.get(key)
                if stamped is None:
                    if include_unverified:
                        out.append((key, None))
                    continue
                try:
                    if date.fromisoformat(stamped) < cutoff:
                        out.append((key, stamped))
                except ValueError:
                    out.append((key, stamped))  # unparseable date is itself a problem
        return sorted(out, key=lambda p: (p[1] or "", p[0]))

    def deprecation(self, model: str, call_type: str = "chat") -> Optional[str]:
        """Return why this model is deprecated, or None if it is not.

        Deliberately separate from :meth:`pricing_source`. A deprecated model
        still has a real price and still costs real money, so it stays
        ``"table"`` - conflating the two would make a retiring model look
        unpriced. What deprecation adds is a *time* signal: this id keeps billing
        normally right up until the provider withdraws it, and the only warning
        is in a vendor changelog nobody reads.

        Resolution goes through the same alias lookup as pricing, so a caller
        sending a provider-prefixed or dated variant gets the same answer as one
        sending the canonical id.

        Returns the human-readable reason (usually a retirement date and the
        migration target), or None.
        """
        registry = self.pricing_data.get(self.DEPRECATED_KEY)
        if not isinstance(registry, dict) or not registry:
            return None

        category = self._section_for(call_type)
        key = self._normalize_model_name(model, category)
        if key and key in registry:
            return registry[key]
        # A model may be priced in one category but deprecated under a key
        # resolved from another (audio entries, for example, are reached with
        # call_type="audio" but may be probed as chat by generic callers).
        for other in ("chat", "audio", "embeddings", "images", "speech_to_text"):
            if other == category or other not in self.pricing_data:
                continue
            key = self._normalize_model_name(model, other)
            if key and key in registry:
                return registry[key]
        return None

    def _resolve_chat_pricing(self, model: str) -> Optional[Dict[str, Any]]:
        """Resolve the pricing dict for a chat model, memoized per model name.

        Returns the model's pricing entry, a parameter-count-based local-model
        price tier for unknown Ollama/HuggingFace models, or None when no pricing
        can be determined. Negative results are cached too, so unknown/internal
        model names do not repeatedly scan the pricing table on the hot path.
        """
        cached = self._chat_pricing_cache.get(model, _MISS)
        if cached is not _MISS:
            return cached

        model_key = self._normalize_model_name(model, "chat")
        if model_key:
            pricing: Optional[Dict[str, Any]] = self.pricing_data["chat"][model_key]
        else:
            # Fallback for unknown local models (Ollama, HuggingFace): estimate
            # pricing based on parameter count parsed from the model name.
            param_count = self._extract_param_count_from_model_name(model)
            if param_count is not None:
                pricing = self._get_local_model_price_tier(param_count)
                logger.info(
                    "Using fallback pricing for unknown local model '%s' with %.2fB parameters: "
                    "$%.4f prompt / $%.4f completion per 1k tokens",
                    model,
                    param_count,
                    pricing["promptPrice"],
                    pricing["completionPrice"],
                )
            else:
                logger.debug("Pricing not found for chat model: %s", model)
                pricing = None

        self._chat_pricing_cache[model] = pricing
        return pricing

    def _calculate_chat_cost_granular(self, model: str, usage: Dict[str, int]) -> Dict[str, float]:
        """Calculate granular cost breakdown for chat models.

        ``usage["prompt_tokens"]`` is the whole input, cached tokens included, unless
        ``usage["prompt_tokens_excludes_cache"]`` is True. Cached tokens the row has a
        price for are billed at that price and the rest of the prompt at the input
        price, so no token is billed twice.

        Returns:
            Dict with keys: total, prompt, completion, reasoning, cache_read, cache_write
        """
        pricing = self._resolve_chat_pricing(model)
        if pricing is None:
            return {
                "total": 0.0,
                "prompt": 0.0,
                "completion": 0.0,
                "reasoning": 0.0,
                "cache_read": 0.0,
                "cache_write": 0.0,
            }

        prompt_tokens = usage.get("prompt_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or 0

        # Cached input. Only tokens the row prices separately leave the prompt
        # bucket; with no cache price they are ordinary input at the input price.
        cache_read_tokens = usage.get("cache_read_input_tokens") or 0
        cache_write_tokens = usage.get("cache_creation_input_tokens") or 0
        priced_read = (
            cache_read_tokens if cache_read_tokens > 0 and "cacheReadPrice" in pricing else 0
        )
        priced_write = (
            cache_write_tokens if cache_write_tokens > 0 and "cacheWritePrice" in pricing else 0
        )
        cache_read_cost = (priced_read / 1000) * (pricing.get("cacheReadPrice") or 0.0)
        cache_write_cost = (priced_write / 1000) * (pricing.get("cacheWritePrice") or 0.0)

        # prompt_tokens is the whole input, cached part included (OpenAI and every
        # OpenAI-compatible host, Gemini, vLLM), unless the usage says it leaves the
        # cache out (Anthropic). Billing it in full and adding the cached tokens
        # again charged them twice. Cache counts larger than prompt_tokens cannot
        # be inside it, so that usage is read as the excluded shape too.
        billable_prompt = prompt_tokens
        if (
            usage.get("prompt_tokens_excludes_cache") is not True
            and priced_read + priced_write <= prompt_tokens
        ):
            billable_prompt = prompt_tokens - priced_read - priced_write

        prompt_cost = (billable_prompt / 1000) * pricing.get("promptPrice", 0.0)
        completion_cost = (completion_tokens / 1000) * pricing.get("completionPrice", 0.0)

        # Reasoning tokens (OpenAI o1 models)
        # Providers send completion_tokens_details=None, or reasoning_tokens=None, for
        # models that do not reason; both used to raise TypeError and lose the cost.
        reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ) or 0
        reasoning_cost = 0.0
        if reasoning_tokens > 0 and "reasoningPrice" in pricing:
            reasoning_cost = (reasoning_tokens / 1000) * pricing.get("reasoningPrice", 0.0)

        total_cost = (
            prompt_cost + completion_cost + reasoning_cost + cache_read_cost + cache_write_cost
        )

        return {
            "total": total_cost,
            "prompt": prompt_cost,
            "completion": completion_cost,
            "reasoning": reasoning_cost,
            "cache_read": cache_read_cost,
            "cache_write": cache_write_cost,
        }

    def _calculate_decision_cost(self, model: str, usage: Dict[str, Any]) -> float:
        """Cost of a decision-model call, from the ``decision`` section only.

        Every verified decision provider bills input only. Cached input is billed at
        the entry's ``cacheReadPrice`` when it has one (gpt-6-luna's is 0: cache reads
        are free), and at the input price otherwise. An unpriced model costs 0.0 here;
        callers check :meth:`pricing_source` first so that 0.0 is never recorded as
        a price.
        """
        model_key = self._normalize_model_name(model, self.DECISION_SECTION)
        if not model_key:
            logger.debug("Pricing not found for decision model: %s", model)
            return 0.0
        entry = self.pricing_data[self.DECISION_SECTION][model_key]
        if not isinstance(entry, dict):
            return 0.0
        prompt_price = entry.get("promptPrice", 0.0) or 0.0
        input_tokens = usage.get("prompt_tokens", 0) or 0
        cached = usage.get("cache_read_input_tokens", 0) or 0
        cost = 0.0
        if cached and "cacheReadPrice" in entry:
            cached = min(cached, input_tokens)
            input_tokens -= cached
            cost += (cached / 1000) * (entry.get("cacheReadPrice") or 0.0)
        cache_write = usage.get("cache_creation_input_tokens", 0) or 0
        if cache_write and "cacheWritePrice" in entry:
            cache_write = min(cache_write, input_tokens)
            input_tokens -= cache_write
            cost += (cache_write / 1000) * (entry.get("cacheWritePrice") or 0.0)
        cost += (input_tokens / 1000) * prompt_price
        completion = usage.get("completion_tokens", 0) or 0
        cost += (completion / 1000) * (entry.get("completionPrice", 0.0) or 0.0)
        return cost

    def _resolve_decision_key(self, model: str) -> Optional[str]:
        """Resolve a decision model id: exact, or a dated / suffixed variant of a key.

        Anchored at the start of the id, unlike the chat lookup's token-boundary
        substring match: "autotrust/JEV-27B" must not bill as TypeSafe's hosted Jev.
        """
        exact = self._exact_index.get(self.DECISION_SECTION)
        if not exact or not model:
            return None
        lowered = model.lower()
        candidates = [lowered]
        for prefix in self.DECISION_VENDOR_PREFIXES:
            if lowered.startswith(prefix):
                candidates.append(lowered[len(prefix) :])
        for name in candidates:
            hit = exact.get(name)
            if hit is not None:
                return hit
        for name in candidates:
            for lower_key, original_key in self._substr_index.get(self.DECISION_SECTION, ()):
                if name.startswith(lower_key) and not name[len(lower_key)].isalnum():
                    return original_key
        return None

    def _calculate_embedding_cost(self, model: str, usage: Dict[str, int]) -> float:
        """Calculate cost for embedding models."""
        model_key = self._normalize_model_name(model, "embeddings")
        if not model_key:
            logger.debug("Pricing not found for embedding model: %s", model)
            return 0.0

        entry = self.pricing_data["embeddings"][model_key]
        # Most entries are a bare per-1k-token price; some are {"promptPrice": ...}
        # objects, on which the multiplication below raised TypeError.
        price_per_1k_tokens = entry.get("promptPrice", 0.0) if isinstance(entry, dict) else entry
        total_tokens = usage.get("prompt_tokens", 0) or usage.get("total_tokens", 0)
        return (total_tokens / 1000) * price_per_1k_tokens

    def _calculate_speech_to_text_cost(self, model: str, usage: Dict[str, Any]) -> float:
        """Speech-to-text entries are priced like chat: per 1,000 prompt / completion tokens."""
        model_key = self._normalize_model_name(model, "speech_to_text")
        if not model_key:
            logger.debug("Pricing not found for speech-to-text model: %s", model)
            return 0.0
        entry = self.pricing_data["speech_to_text"][model_key]
        if not isinstance(entry, dict):
            return 0.0
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        return (prompt_tokens / 1000) * entry.get("promptPrice", 0.0) + (
            completion_tokens / 1000
        ) * entry.get("completionPrice", 0.0)

    def _calculate_image_cost(self, model: str, usage: Dict[str, Any]) -> float:
        """Calculate cost for image generation models."""
        model_key = self._normalize_model_name(model, "images")
        if not model_key:
            logger.debug("Pricing not found for image model: %s", model)
            return 0.0

        pricing_info = self.pricing_data["images"][model_key]
        quality = usage.get("quality", "standard")
        size = usage.get("size")
        n = usage.get("n", 1)

        # A bare number is a flat price per image, whatever the size or quality.
        # `quality not in pricing_info` raised TypeError on it.
        if isinstance(pricing_info, (int, float)):
            return float(pricing_info) * n

        if quality not in pricing_info:
            logger.warning("Quality '%s' not found for image model %s", quality, model_key)
            return 0.0

        # Handle pricing per million pixels
        if "1000000" in pricing_info[quality]:
            price_per_million_pixels = pricing_info[quality]["1000000"]
            height = usage.get("height", 0)
            width = usage.get("width", 0)
            return (height * width / 1_000_000) * price_per_million_pixels * n

        if not size:
            logger.warning("Image size not provided for model %s", model_key)
            return 0.0

        if size not in pricing_info[quality]:
            logger.warning(
                "Size '%s' not found for image model %s with quality '%s'", size, model_key, quality
            )
            return 0.0

        price_per_image = pricing_info[quality][size]
        return price_per_image * n

    # Audio prices carry their unit in the key, because a bare number cannot say
    # what it is per. Maps the declared unit to the usage key it bills against and
    # the divisor applied to that quantity.
    AUDIO_UNITS = {
        "per_second": ("seconds", 1),
        "per_1k_chars": ("characters", 1000),
        "per_1k_tokens": ("tokens", 1000),
    }

    # Token-billed speech models price input and output tokens differently (OpenAI's
    # gpt-4o-transcribe: $2.50/1M in, $10/1M out). One blended rate is wrong for every
    # clip, so these entries name a rate per side, and optionally per modality.
    AUDIO_SPLIT_UNITS = {
        "per_1k_input_tokens": "input_tokens",
        "per_1k_output_tokens": "output_tokens",
        "per_1k_input_audio_tokens": "input_audio_tokens",
        "per_1k_input_text_tokens": "input_text_tokens",
        "per_1k_output_audio_tokens": "output_audio_tokens",
        "per_1k_output_text_tokens": "output_text_tokens",
    }

    def _split_audio_cost(
        self, model_key: str, pricing: Dict[str, Any], usage: Dict[str, Any]
    ) -> float:
        """Price a split-rate audio entry; refuse (0.0) when the usage lacks a priced side.

        For each side the entry prices (input, output): per-modality rates apply to the
        per-modality counts when both are present, with the side's own rate covering any
        modality that has no rate of its own; otherwise the side's rate applies to the
        side's total. A side the entry prices but the usage does not report makes the
        whole call unpriced, since half a bill would read as the bill.
        """
        total = 0.0
        for side in ("input", "output"):
            side_rate = pricing.get(f"per_1k_{side}_tokens")
            modal_rates = {
                m: pricing[f"per_1k_{side}_{m}_tokens"]
                for m in ("audio", "text")
                if f"per_1k_{side}_{m}_tokens" in pricing
            }
            if side_rate is None and not modal_rates:
                continue
            modal_counts = {
                m: usage[f"{side}_{m}_tokens"]
                for m in ("audio", "text")
                if isinstance(usage.get(f"{side}_{m}_tokens"), (int, float))
            }
            side_total = usage.get(f"{side}_tokens")
            if modal_rates and modal_counts:
                for m, count in modal_counts.items():
                    rate = modal_rates.get(m, side_rate)
                    if rate is None:
                        return self._refuse_split(model_key, side, usage)
                    total += count / 1000 * rate
                # Tokens of the side not covered by a modality count (a provider that
                # reports only some of them) are priced at the side's rate.
                if isinstance(side_total, (int, float)) and side_rate is not None:
                    rest = side_total - sum(modal_counts.values())
                    if rest > 0:
                        total += rest / 1000 * side_rate
            elif side_rate is not None and isinstance(side_total, (int, float)):
                total += side_total / 1000 * side_rate
            else:
                return self._refuse_split(model_key, side, usage)
        return total

    @staticmethod
    def _refuse_split(model_key: str, side: str, usage: Dict[str, Any]) -> float:
        logger.warning(
            "Audio model %s prices %s tokens but usage supplied %s; refusing to price "
            "rather than bill part of the call.",
            model_key,
            side,
            sorted(usage) or "nothing",
        )
        return 0.0

    def _calculate_audio_cost(self, model: str, usage: Dict[str, int]) -> float:
        """Calculate cost for audio models.

        An entry is either a declared-unit mapping - ``{"per_second": 6.11e-05}``,
        ``{"per_1k_chars": 0.10}``, ``{"per_1k_tokens": 0.0025}`` - or a bare
        number in the legacy shape, where the unit is inferred from whatever the
        caller passed.

        Inference is what made the audio table wrong for months. Text-to-speech
        bills per character and transcription per second, but both were stored as
        an undifferentiated float, so nothing in the data distinguished
        ``0.10 per 1000 characters`` from ``0.10 per second`` - a factor of
        thousands, silently. Declaring the unit makes that mismatch detectable
        instead of plausible.
        """
        model_key = self._normalize_model_name(model, "audio")
        if not model_key:
            logger.debug("Pricing not found for audio model: %s", model)
            return 0.0

        pricing = self.pricing_data["audio"][model_key]

        if isinstance(pricing, dict) and any(k in pricing for k in self.AUDIO_SPLIT_UNITS):
            return self._split_audio_cost(model_key, pricing, usage)

        if isinstance(pricing, dict):
            for unit, (usage_key, divisor) in self.AUDIO_UNITS.items():
                if unit not in pricing:
                    continue
                if usage_key in usage:
                    return (usage[usage_key] / divisor) * pricing[unit]
                # The entry states its unit and the caller billed in another one.
                # Guessing here is how a 60x error looks reasonable, so refuse and
                # say so - loudly, because it means the data or the caller is wrong.
                logger.warning(
                    "Audio model %s is priced %s but usage supplied %s; refusing to "
                    "price rather than assume a conversion.",
                    model_key,
                    unit,
                    sorted(usage) or "nothing",
                )
                return 0.0
            logger.warning("Audio model %s has no recognised price unit", model_key)
            return 0.0

        # Legacy shape: a bare number whose unit is whatever the caller implies.
        if "characters" in usage:
            return (usage["characters"] / 1000) * pricing
        if "seconds" in usage:
            return usage["seconds"] * pricing

        logger.warning(
            "Could not determine usage unit for audio model %s. Expected 'characters' or 'seconds'.",
            model_key,
        )
        return 0.0

    def _normalize_model_name(self, model: str, category: str) -> Optional[str]:
        """Normalize model name to match pricing keys for a specific category.

        Memoized per ``(model, category)`` including negative results, backed by
        the precomputed exact/substring indices from :meth:`_build_indices`.
        """
        # Staleness check runs BEFORE the memo lookup, not inside the resolver.
        # Memoization caches negative results too, so a name looked up before an
        # out-of-band in-place addition would otherwise keep returning the
        # cached None and never reach the resolver's guard. One dict length
        # comparison per call is cheap enough to keep on the hot path.
        cat_data = self._pricing_data.get(category)
        if isinstance(cat_data, dict) and self._indexed_counts.get(category) != len(cat_data):
            self._build_indices()

        cache_key = (model, category)
        cached = self._norm_cache.get(cache_key, _MISS)
        if cached is not _MISS:
            return cached
        result = self._resolve_model_key(model, category)
        self._norm_cache[cache_key] = result
        return result

    def resolve_model_key(self, model: str, call_type: str = "chat") -> Optional[str]:
        """The pricing-table key that prices ``model`` for ``call_type``, or None.

        The public form of the lookup every cost uses: an exact (case-insensitive)
        key first; otherwise a key found inside the name on token boundaries, if
        what follows it still names the same model (see :func:`_remainder_rank`).
        None means unpriced - never a different model's key.
        """
        return self._normalize_model_name(model, self._section_for(call_type))

    def _resolve_model_key(
        self, model: str, category: str, _scan_only: bool = False
    ) -> Optional[str]:
        """Resolve a model name to its pricing key using precomputed indices.

        Case-insensitive exact match first. Otherwise every key found inside the
        name on token boundaries is a candidate, ranked by what follows it
        (:func:`_remainder_rank`): a key that ends the name, then one followed
        only by a same-model suffix, then one followed by anything else that does
        not name another version, release or modality. Within a rank the longest
        key wins. No acceptable candidate means None (unpriced).
        """
        cat_data = self._pricing_data.get(category)
        if not isinstance(cat_data, dict) or not cat_data:
            return None
        # Detect out-of-band in-place additions/removals to pricing_data[category]
        # (callers that mutate the nested dict instead of reassigning pricing_data)
        # and rebuild the indices so lookups stay correct. This runs only on a memo
        # miss, so the warm hot path (all cache hits) never pays for it.
        # Compare against the size the index was built from. Comparing against
        # len(self._exact_index[category]) instead looks equivalent but is not:
        # pricing keys that differ only by case (MiniMax-M2.5 / minimax-m2.5)
        # collapse into a single exact-index entry, so that count is
        # permanently below len(cat_data). The mismatch then fired on every
        # memo miss, rebuilding all indices and clearing _norm_cache each time,
        # which defeated memoisation entirely and made every lookup pay a full
        # index rebuild.
        if self._indexed_counts.get(category) != len(cat_data):
            self._build_indices()
        if category == self.DECISION_SECTION:
            return self._resolve_decision_key(model)
        exact = self._exact_index.get(category)
        if not exact:
            return None
        normalized_model = model.lower()
        hit = exact.get(normalized_model)
        if hit is not None:
            return hit
        refuse_other_modality = category == "chat"
        substr = self._substr_index.get(category, ())
        # A key can only match where it starts and ends on token boundaries, so
        # the candidates are the name's boundary-aligned substrings. A name has
        # few of those, so looking each up in the exact index is cheaper than
        # testing every key against the name - except for a name with very many
        # separators, where the key scan is the cheaper of the two. Both give the
        # same answer.
        starts, ends = {0}, {len(normalized_model)}
        for i, ch in enumerate(normalized_model):
            if not ch.isalnum():
                starts.update((i, i + 1))
                ends.update((i, i + 1))
        if not _scan_only and len(starts) * len(ends) < len(substr):
            order = self._key_order.get(category, {})
            first_key = self._first_key.get(category, {})
            best: Optional[Tuple[int, int, str]] = None  # (rank, longest-first order, key)
            for i in starts:
                for j in ends:
                    if j <= i:
                        continue
                    lower_key = normalized_model[i:j]
                    # Spans between token boundaries satisfy the boundary rule by
                    # construction. Keys differing only by case resolve to the first
                    # in longest-first order, as the key scan below does.
                    original_key = first_key.get(lower_key)
                    if original_key is None:
                        continue
                    r = _remainder_rank(lower_key, normalized_model[j:], refuse_other_modality)
                    if r is None:
                        continue
                    cand = (r, order.get(lower_key, 0), original_key)
                    if best is None or cand < best:
                        best = cand
            return best[2] if best else None
        best_rank: Optional[int] = None
        best_key: Optional[str] = None
        for lower_key, original_key in substr:  # longest-first
            # Containment alone is not enough: a short key ("o1", "o3", "auto")
            # matches inside an unrelated name and bills that model's price.
            # See _matches_on_token_boundary.
            if lower_key not in normalized_model:
                continue
            rank: Optional[int] = None
            for end in _boundary_match_ends(normalized_model, lower_key):
                r = _remainder_rank(lower_key, normalized_model[end:], refuse_other_modality)
                if r is not None and (rank is None or r < rank):
                    rank = r
                    if r == 0:
                        break
            if rank is None:
                continue
            if rank == 0:
                # Keys are scanned longest-first, so the first key that is the
                # whole rest of the name is the best possible candidate.
                return original_key
            if best_rank is None or rank < best_rank:
                best_rank, best_key = rank, original_key
        return best_key

    def _extract_param_count_from_model_name(self, model: str) -> Optional[float]:
        """Extract parameter count from Ollama or HuggingFace model name.

        Supports both explicit size indicators and common model size names.

        Examples:
            Ollama models:
            "smollm2:360m" -> 0.36
            "llama3:7b" -> 7.0
            "llama3.1:70b" -> 70.0
            "deepseek-r1:32b" -> 32.0

            HuggingFace models:
            "gpt2" -> 0.124 (base)
            "gpt2-xl" -> 1.5
            "bert-base-uncased" -> 0.11
            "bert-large-uncased" -> 0.34
            "t5-small" -> 0.06
            "t5-xxl" -> 11.0
            "llama-2-7b" -> 7.0
            "mistral-7b-v0.1" -> 7.0

        Returns:
            Parameter count in billions, or None if not parseable.
        """
        model_lower = model.lower()

        # First try explicit parameter count patterns (e.g., 135m, 7b, 70b)
        # Matches: digits followed by optional decimal, then 'm' or 'b'.
        # The size token may be closed by any non-alphanumeric character, not
        # just space/colon/dash: fine-tune and checkpoint names routinely use
        # '_' or '.' as the separator ("MMPO_Gemma_7b_gamma1.1",
        # "smollm2-135M_pretrained_400k"), and restricting the delimiter set
        # dropped those to an unpriced $0.00 instead of the local-size tier.
        pattern = r"(\d+(?:\.\d+)?)(m|b)(?:[^a-z0-9]|$)"
        match = re.search(pattern, model_lower)
        if match:
            value = float(match.group(1))
            unit = match.group(2)
            if unit == "m":
                return value / 1000  # Convert millions to billions
            elif unit == "b":
                return value

        # Fallback to common model size indicators for HuggingFace models
        # These are approximate values based on typical model sizes
        size_map = {
            # T5 family
            "t5-small": 0.06,
            "t5-base": 0.22,
            "t5-large": 0.77,
            "t5-xl": 3.0,
            "t5-xxl": 11.0,
            # GPT-2 family
            "gpt2-small": 0.124,
            "gpt2-medium": 0.355,
            "gpt2-large": 0.774,
            "gpt2-xl": 1.5,
            "gpt2": 0.124,  # default GPT-2 is small
            # BERT family
            "bert-tiny": 0.004,
            "bert-mini": 0.011,
            "bert-small": 0.029,
            "bert-medium": 0.041,
            "bert-base": 0.11,
            "bert-large": 0.34,
            # Generic size indicators (fallback)
            "tiny": 0.01,
            "mini": 0.02,
            "small": 0.06,
            "base": 0.11,
            "medium": 0.35,
            "large": 0.77,
            "xl": 1.5,
            "xxl": 11.0,
        }

        # Check for size indicators in the model name. The generic entries below
        # ("mini", "xl", "tiny", ...) are short enough to appear inside unrelated
        # words - "mini" is in "gemini", "xl" is in "sdxl" - so a bare
        # containment test invents a parameter count, and from it a fabricated
        # local-model price, for models that simply have no pricing entry. A
        # fabricated price is worse than none: downstream it is indistinguishable
        # from a real one. Require a token boundary here too.
        for size_key, param_count in size_map.items():
            if size_key in model_lower and _matches_on_token_boundary(model_lower, size_key):
                return param_count

        return None

    def _get_local_model_price_tier(self, param_count_billions: float) -> Dict[str, float]:
        """Get pricing tier based on parameter count for local models (Ollama, HuggingFace).

        Local models (Ollama, HuggingFace Transformers) are free but consume GPU power
        and electricity. We estimate costs based on parameter count and comparable
        cloud API pricing.

        Price Tiers (based on parameter count):
        - Tiny (< 1B params): $0.0001 / $0.0002 (prompt/completion)
        - Small (1-10B): $0.0003 / $0.0006
        - Medium (10-20B): $0.0005 / $0.001
        - Large (20-80B): $0.0008 / $0.0008
        - XLarge (80B+): $0.0012 / $0.0012

        Args:
            param_count_billions: Model parameter count in billions

        Returns:
            Dict with promptPrice and completionPrice
        """
        if param_count_billions < 1.0:
            return {"promptPrice": 0.0001, "completionPrice": 0.0002}
        elif param_count_billions < 10.0:
            return {"promptPrice": 0.0003, "completionPrice": 0.0006}
        elif param_count_billions < 20.0:
            return {"promptPrice": 0.0005, "completionPrice": 0.001}
        elif param_count_billions < 80.0:
            return {"promptPrice": 0.0008, "completionPrice": 0.0008}
        else:
            return {"promptPrice": 0.0012, "completionPrice": 0.0012}


class ProviderPricing:
    """A view of a :class:`CostCalculator` that prefers one host's own prices.

    The pricing table is keyed by model name, and a model sold by several hosts is
    priced at the model maker's rate. A host that charges its own rate stores it
    under ``"<provider>/<model id>"``. This view looks that key up first (exact,
    case-insensitive) and falls back to the shared lookup when the host has no row
    for the model, so an unlisted model is priced exactly as it was before.

    ``cached_in_prompt`` is accepted and ignored. Since 1.49.1 the calculator
    itself bills cached tokens once for any usage that does not carry
    ``prompt_tokens_excludes_cache``, so a host no longer has to ask for it.

    Everything else is delegated to the wrapped calculator.
    """

    def __init__(
        self, calculator: "CostCalculator", provider: str, cached_in_prompt: bool = False
    ) -> None:
        self._calculator = calculator
        self._prefix = f"{provider}/"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._calculator, name)

    def scoped_model(self, model: Any, call_type: str = "chat") -> Any:
        """``"<provider>/<model>"`` when the table has that exact row, else ``model``."""
        if not isinstance(model, str) or not model:
            return model
        scoped = f"{self._prefix}{model}"
        key = self._calculator.resolve_model_key(scoped, call_type)
        if isinstance(key, str) and key.lower() == scoped.lower():
            return scoped
        return model

    def calculate_cost(self, model: str, usage: Dict[str, Any], call_type: str) -> float:
        model = self.scoped_model(model, call_type)
        return self._calculator.calculate_cost(model, usage, call_type)

    def calculate_granular_cost(
        self, model: str, usage: Dict[str, Any], call_type: str
    ) -> Dict[str, float]:
        model = self.scoped_model(model, call_type)
        return self._calculator.calculate_granular_cost(model, usage, call_type)

    def pricing_source(self, model: str, call_type: str = "chat") -> str:
        return self._calculator.pricing_source(self.scoped_model(model, call_type), call_type)

    def price_checked(self, model: str, call_type: str = "chat") -> Optional[str]:
        return self._calculator.price_checked(self.scoped_model(model, call_type), call_type)

    def deprecation(self, model: str, call_type: str = "chat") -> Optional[str]:
        return self._calculator.deprecation(self.scoped_model(model, call_type), call_type)

    def resolve_model_key(self, model: str, call_type: str = "chat") -> Optional[str]:
        return self._calculator.resolve_model_key(self.scoped_model(model, call_type), call_type)
