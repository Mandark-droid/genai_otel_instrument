"""Regression tests for newly added model pricing entries.

Unlike ``test_cost_calculator.py`` (which mocks ``_load_pricing`` and uses a
tiny hand-built table), these tests instantiate a real ``CostCalculator`` so
they load the shipped ``genai_otel/llm_pricing.json``. They guard against a
model entry being dropped, renamed, or mis-priced, and they exercise the
exact-match and longest-substring (dated-snapshot) lookup paths that the
provider-prefixed and snapshot aliases rely on.
"""

import pytest

from genai_otel.cost_calculator import CostCalculator


@pytest.fixture(scope="module")
def calc():
    return CostCalculator()


# (model_id, promptPrice, completionPrice) per 1k tokens
NEW_CHAT_MODELS = [
    ("claude-opus-4-8", 0.005, 0.025),
    ("claude-opus-4.8", 0.005, 0.025),
    ("claude-fable-5", 0.01, 0.05),
    ("gpt-5.5-mini", 0.0004, 0.0016),
    ("gpt-5.5-nano", 0.0001, 0.0004),
    ("gpt-5.5-pro", 0.03, 0.18),
    ("gemini-3.5-flash", 0.0015, 0.009),
    ("gemini/gemini-3.5-flash", 0.0015, 0.009),
    ("MiniMax-M3", 0.0003, 0.0012),
    ("minimax-m3", 0.0003, 0.0012),
    ("MiniMax-M3-highspeed", 0.0006, 0.0024),
    # --- June 2026 sweep (models.dev + vendor docs) ---
    ("claude-sonnet-5", 0.002, 0.01),
    ("anthropic.claude-sonnet-5", 0.002, 0.01),
    ("kimi-k2.7-code", 0.00095, 0.004),
    ("kimi-k2.7-code-highspeed", 0.0019, 0.008),
    ("moonshotai/kimi-k2.7-code", 0.00095, 0.004),
    ("north-mini-code-1-0", 0.0, 0.0),
    ("cohere/north-mini-code", 0.0, 0.0),
    ("nvidia/nemotron-3-ultra-550b-a55b", 0.0005, 0.0025),
    ("nemotron-3-ultra-550b-a55b", 0.0005, 0.0025),
    ("mimo-v2-flash", 0.00014, 0.00028),
    ("mimo-v2-omni", 0.00014, 0.00028),
    ("mimo-v2-pro", 0.000435, 0.00087),
    ("mimo-v2.5", 0.00014, 0.00028),
    ("mimo-v2.5-pro", 0.000435, 0.00087),
    ("mimo-v2.5-pro-ultraspeed", 0.001305, 0.00261),
    ("xiaomi/mimo-v2.5-pro", 0.000435, 0.00087),
    ("glm-5.2", 0.0014, 0.0044),
    ("zai/glm-5.2", 0.0014, 0.0044),
    ("qwen3.7-plus", 0.0005, 0.003),
    ("dashscope/qwen3.7-plus", 0.0005, 0.003),
    ("longcat-2.0", 0.00075, 0.00295),
    ("meituan/longcat-2.0", 0.00075, 0.00295),
    ("longcat-flash-chat", 0.0002, 0.0008),
    ("fugu-ultra", 0.005, 0.03),
    ("sakana/fugu-ultra", 0.005, 0.03),
    # --- September 2026 catch-up, added ahead of the Oct 3 sweep ---------------
    # Fable 5.1 and Gemini 3.8 Flash shipped on 2026-09-01/02, after the August
    # sweep's window. Until these keys existed, "gemini-3.8-flash" resolved to
    # nothing and fell through to the local-model heuristic, and every Bedrock
    # regional Fable 5.1 profile was billed at the global rate.
    ("claude-fable-5-1", 0.01, 0.05),
    ("claude-fable-5.1", 0.01, 0.05),
    ("claude-fable-5-1@default", 0.01, 0.05),
    ("anthropic.claude-fable-5-1", 0.01, 0.05),
    ("global.anthropic.claude-fable-5-1", 0.01, 0.05),
    # Regional and multi-region endpoints carry a 10 percent premium over the
    # global endpoint. Source: platform.claude.com/docs/en/about-claude/pricing
    ("us.anthropic.claude-fable-5-1", 0.011, 0.055),
    ("eu.anthropic.claude-fable-5-1", 0.011, 0.055),
    ("au-anthropic-claude-fable-5-1", 0.011, 0.055),
    ("jp-anthropic-claude-fable-5-1", 0.011, 0.055),
    # --- Fable 5.2 (released 2026-11-09): $8 / $40, cheaper than 5.1. A "5-2" name must
    # never fall back to the 5.1 price (the lookup rule refuses a new version).
    ("claude-fable-5-2", 0.008, 0.04),
    ("claude-fable-5.2", 0.008, 0.04),
    ("claude-fable-5-2@default", 0.008, 0.04),
    ("anthropic.claude-fable-5-2", 0.008, 0.04),
    ("global.anthropic.claude-fable-5-2", 0.008, 0.04),
    ("us.anthropic.claude-fable-5-2", 0.0088, 0.044),
    ("eu-anthropic-claude-fable-5-2", 0.0088, 0.044),
    ("claude-fable-5-2-fast", 0.016, 0.08),
    ("gemini-3.8-flash", 0.00075, 0.00375),
    ("gemini-3-8-flash", 0.00075, 0.00375),
    ("gemini/gemini-3.8-flash", 0.00075, 0.00375),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", NEW_CHAT_MODELS)
def test_new_chat_model_cost(calc, model, prompt_price, completion_price):
    """Each new model resolves and prices 1k prompt + 1k completion correctly."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["total"] == pytest.approx(prompt_price + completion_price)


# Dated/preview snapshot suffixes must route to the right variant via the
# longest-substring fallback, NOT collapse onto a shorter sibling key.
SNAPSHOT_ROUTING = [
    ("gpt-5.5-mini-2026-04-01", "gpt-5.5-mini"),
    ("gpt-5.5-nano-2026-04-01", "gpt-5.5-nano"),
    ("gpt-5.5-2026-04-01", "gpt-5.5"),
    ("claude-opus-4-8-20260514", "claude-opus-4-8"),
    ("claude-fable-5-20260601", "claude-fable-5"),
    ("claude-fable-5[1m]", "claude-fable-5"),
    ("gemini-3.5-flash-preview-05-19", "gemini-3.5-flash"),
    # June 2026 sweep: novel snapshots must route to the new family, not a
    # shorter sibling (e.g. sonnet-5 must NOT collapse onto sonnet-4-5, and the
    # MiMo UltraSpeed tier must NOT collapse onto the cheaper mimo-v2.5-pro).
    ("claude-sonnet-5-20260815", "claude-sonnet-5"),
    ("fugu-ultra-20260901", "fugu-ultra"),
    ("glm-5.2-2026-06-13", "glm-5.2"),
    ("kimi-k2.7-code-20260612", "kimi-k2.7-code"),
    ("mimo-v2.5-pro-ultraspeed-preview", "mimo-v2.5-pro-ultraspeed"),
    # September 2026: 5.1 must not collapse onto claude-fable-5, and a regional
    # profile must not collapse onto the global one (a 10 percent under-bill).
    ("claude-fable-5-1-20260901", "claude-fable-5-1"),
    ("vertex_ai/claude-fable-5-1", "claude-fable-5-1"),
    ("bedrock/us.anthropic.claude-fable-5-1", "us.anthropic.claude-fable-5-1"),
    ("gemini-3.8-flash-preview-09-02", "gemini-3.8-flash"),
    ("vertexai/gemini-3.8-flash", "gemini-3.8-flash"),
]


@pytest.mark.parametrize("requested,expected_key", SNAPSHOT_ROUTING)
def test_snapshot_alias_routing(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


# --- July / August 2026 sweep ------------------------------------------------
# The scheduled monthly refresh did not deliver these: the 2026-08-03 run of the
# routine fired but produced no branch, PR or draft release, so July's releases
# were never imported. Backfilled from models.dev (first-party + hyperscaler
# providers only).
JULY_AUGUST_2026_MODELS = [
    # July
    ("claude-opus-5", 0.005, 0.025),
    ("anthropic.claude-opus-5", 0.005, 0.025),
    ("kimi-k3", 0.003, 0.015),
    ("moonshotai/Kimi-K3", 0.003, 0.015),
    ("gemini-3.6-flash", 0.0015, 0.0075),
    ("gemini-3-6-flash", 0.0015, 0.0075),
    ("gemini-3-5-flash-lite", 0.0003, 0.0025),
    ("thinkingmachines/Inkling", 0.00187, 0.00468),
    ("tencent/Hy3", 0.00014, 0.00058),
    # August
    ("qwen3.8-max", 0.002, 0.006),
    ("muse-spark-1.2", 0.00125, 0.00425),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", JULY_AUGUST_2026_MODELS)
def test_july_august_2026_model_cost(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)


# Vendors write "gpt-4.1"; callers and eval harnesses frequently send
# "gpt-4-1". A dotted key cannot match a dashed name as a substring, so before
# the punctuation aliases these fell through to a shorter, unrelated key -
# "gpt-4-1" landed on "gpt-4" and was billed at $30/1M instead of $2/1M.
# Each case below is a real mis-billing, so assert the price, not just the key.
PUNCTUATION_ALIASES = [
    ("gpt-4-1", 0.002, 0.008),
    ("gpt-4-1-mini", 0.0004, 0.0016),
    ("gpt-4-1-nano", 0.0001, 0.0004),
    ("gpt-5-1-codex-mini", 0.00025, 0.002),
    ("gpt-5-4-pro", 0.03, 0.18),
    ("glm-5-1", 0.0014, 0.0044),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", PUNCTUATION_ALIASES)
def test_dashed_version_alias_does_not_fall_back_to_shorter_key(
    calc, model, prompt_price, completion_price
):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)


def test_gpt_4_1_is_not_billed_as_gpt_4(calc):
    """The specific regression above, stated as its own case."""
    assert calc._normalize_model_name("gpt-4-1", "chat") != "gpt-4"
    usage = {"prompt_tokens": 1000, "completion_tokens": 0}
    gpt4 = calc.calculate_granular_cost("gpt-4", usage, "chat")
    gpt41 = calc.calculate_granular_cost("gpt-4-1", usage, "chat")
    assert gpt41["prompt"] < gpt4["prompt"]


# Embeddings, rerankers and ASR models live in their own categories with their
# own value shapes. Several are also already keyed under "embeddings", so
# letting them into "chat" would both duplicate the entry and add keys to the
# chat substring index that no chat call should ever match.
NON_CHAT_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
    "mistral-embed",
    "gemini-embedding-001",
    "whisper-large-v3",
]


@pytest.mark.parametrize("model", NON_CHAT_MODELS)
def test_embedding_and_asr_models_are_not_in_the_chat_table(calc, model):
    assert model not in calc.pricing_data["chat"]


# Free-tier listings (NVIDIA NIM, Groq, zai *-flash, llama.com) quote 0/0 on
# models.dev. Importing those would have been actively harmful: the free-tier id
# is the LONGER key, so it would win the substring race and shadow the paid
# entry for the same family, silently reporting real spend as $0.00. They are
# skipped at import, so these names must still reach a paid price - or no price
# at all, which the pricing_source attribute reports honestly.
FREE_TIER_IDS_THAT_MUST_NOT_SHADOW = [
    "glm-4.5-flash",
    "glm-4.7-flash",
    "meta/llama-3.1-8b-instruct",
    "google/gemma-3n-e4b-it",
]


@pytest.mark.parametrize("model", FREE_TIER_IDS_THAT_MUST_NOT_SHADOW)
def test_free_tier_listings_do_not_shadow_paid_pricing(calc, model):
    key = calc._normalize_model_name(model, "chat")
    if key is None:
        return  # no price at all is acceptable; a bogus $0 price is not
    entry = calc.pricing_data["chat"][key]
    assert not (
        entry.get("promptPrice") == 0 and entry.get("completionPrice") == 0
    ), f"{model} resolved to {key}, a $0/$0 entry that would report real spend as free"


# --- 2026-08-13 additions -------------------------------------------------
# Muse Glimmer 30B, Nemotron 3.5 Lightning, and the Qwen3.8-2.4T alias.
# "2.4T" is Qwen3.8-Max's parameter count rather than a separate model, so the
# alias must land on the same price - a distinct entry would let the two drift.
AUGUST_2026_MODELS = [
    ("muse-glimmer-30b", 0.0003, 0.0012),
    ("muse-glimmer", 0.0003, 0.0012),
    ("meta/muse-glimmer-30b", 0.0003, 0.0012),
    ("nemotron-3.5-lightning", 0.00008, 0.0002),
    ("nemotron-3-5-lightning", 0.00008, 0.0002),
    ("nvidia/nemotron-3.5-lightning", 0.00008, 0.0002),
    ("qwen3.8-2.4t", 0.002, 0.006),
    ("qwen3.8-2-4t", 0.002, 0.006),
    ("Qwen/Qwen3.8-2.4T", 0.002, 0.006),
    # September 3 catch-up sweep: DeepSeek V4 Flash Vision Exp (2026-08-21) was
    # missed by the original August sweep. Without an explicit key it fell
    # through to deepseek-v4-flash by substring, which happened to be the same
    # prompt/completion price but had no reasoning or cache-read rate at all.
    # Prices below reflect the 2026-09-10 DeepSeek V4.1 Flash reprice/rename
    # (see SEPTEMBER_2026_MODELS / deepseek-flash); both ids were repriced in
    # place because they resolve to the same live model under the new name.
    ("deepseek-v4-flash-vision-exp", 0.00015, 0.0006),
    ("deepseek/v4-flash-vision-exp", 0.00015, 0.0006),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", AUGUST_2026_MODELS)
def test_august_2026_models_priced(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    granular = calc.calculate_granular_cost(model, usage, "chat")
    assert granular["total"] == pytest.approx(prompt_price + completion_price)


def test_qwen38_2_4t_matches_max(calc):
    """The alias must track qwen3.8-max exactly; drift would bill the same model
    two different ways depending on which id the caller happened to send."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    alias = calc.calculate_granular_cost("qwen3.8-2.4t", usage, "chat")["total"]
    canonical = calc.calculate_granular_cost("qwen3.8-max", usage, "chat")["total"]
    assert alias == pytest.approx(canonical)


@pytest.mark.parametrize(
    "model,expected_key",
    [
        # Must not be swallowed by a shorter nemotron sibling.
        ("nemotron-3.5-lightning", "nemotron-3.5-lightning"),
        ("nvidia/nemotron-3.5-lightning", "nvidia/nemotron-3.5-lightning"),
        # Must not resolve to the muse-spark family it was distilled from.
        ("muse-glimmer-30b", "muse-glimmer-30b"),
        # Must not collapse onto the shorter deepseek-v4-flash sibling.
        ("deepseek-v4-flash-vision-exp", "deepseek-v4-flash-vision-exp"),
        ("deepseek-v4-flash-vision-exp-20260821", "deepseek-v4-flash-vision-exp"),
    ],
)
def test_august_2026_routing_not_shadowed(calc, model, expected_key):
    assert calc._normalize_model_name(model, "chat") == expected_key


def test_muse_glimmer_does_not_shadow_muse_spark(calc):
    """Adding muse-glimmer must leave the distilled-from family alone."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    spark = calc.calculate_granular_cost("muse-spark-1.2", usage, "chat")["total"]
    assert spark == pytest.approx(0.00125 + 0.00425)


# --- September 2026 monthly sweep (target month: August 2026) --------------
# GLM-5.3, GLM-5.3-Flash and Grok 4.6 were previously invisible: their names
# were only ever resolved via the longest-substring fallback, and the
# pre-existing shorter siblings ("glm-5", "grok-4") won that race, so every
# call silently billed at the OLD model's rate. Qwen3.8 Flash, Qwen3.8 27B,
# Gemini 3.7 Flash, Sakana Namazu and Solar Pro 4 had no entry at all.
SEPTEMBER_2026_SWEEP_MODELS = [
    ("glm-5.3", 0.0014, 0.0044),
    ("glm-5-3", 0.0014, 0.0044),
    ("zai/glm-5.3", 0.0014, 0.0044),
    ("THUDM/GLM-5.3", 0.0014, 0.0044),
    ("glm-5.3-flash", 0.000075, 0.00025),
    ("glm-5-3-flash", 0.000075, 0.00025),
    ("zai/glm-5.3-flash", 0.000075, 0.00025),
    ("grok-4.6", 0.002, 0.006),
    ("grok-4-6", 0.002, 0.006),
    ("xai/grok-4.6", 0.002, 0.006),
    ("xai.grok-4.6", 0.002, 0.006),
    ("us.xai.grok-4.6", 0.002, 0.006),
    ("qwen3.8-flash", 0.00015, 0.00047),
    ("qwen3-8-flash", 0.00015, 0.00047),
    ("dashscope/qwen3.8-flash", 0.00015, 0.00047),
    ("qwen3.8-27b", 0.0004, 0.003),
    ("qwen3-8-27b", 0.0004, 0.003),
    ("Qwen/Qwen3.8-27B", 0.0004, 0.003),
    ("gemini-3.7-flash", 0.00075, 0.00375),
    ("gemini-3-7-flash", 0.00075, 0.00375),
    ("gemini/gemini-3.7-flash", 0.00075, 0.00375),
    ("gemini-flash-latest", 0.00075, 0.00375),
    ("sakana-namazu", 0.00095, 0.004),
    ("sakana/sakana-namazu", 0.00095, 0.004),
    ("solar-pro4", 0.0003, 0.0012),
    ("upstage/solar-pro4", 0.0003, 0.0012),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", SEPTEMBER_2026_SWEEP_MODELS)
def test_september_2026_sweep_model_cost(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["total"] == pytest.approx(prompt_price + completion_price)


# Novel dated/preview snapshots must route to the new family via the
# longest-substring fallback rather than collapsing onto a shorter sibling.
SEPTEMBER_2026_SNAPSHOT_ROUTING = [
    ("glm-5.3-20260814", "glm-5.3"),
    ("glm-5.3-flash-20260826", "glm-5.3-flash"),
    ("grok-4.6-0812", "grok-4.6"),
    ("qwen3.8-flash-preview", "qwen3.8-flash"),
    ("gemini-3.7-flash-preview-08-13", "gemini-3.7-flash"),
]


@pytest.mark.parametrize("requested,expected_key", SEPTEMBER_2026_SNAPSHOT_ROUTING)
def test_september_2026_snapshot_alias_routing(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


def test_glm_5_3_does_not_shadow_or_get_shadowed_by_glm_5(calc):
    """GLM-5.3 must resolve to its own price rather than the older GLM-5 (Feb
    2026) entry that previously shadowed it via a shorter substring match."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    glm5 = calc.calculate_granular_cost("glm-5", usage, "chat")["total"]
    glm53 = calc.calculate_granular_cost("glm-5.3", usage, "chat")["total"]
    assert glm5 == pytest.approx(0.001 + 0.0032)
    assert glm53 == pytest.approx(0.0014 + 0.0044)
    assert glm53 != pytest.approx(glm5)


def test_glm_5_3_flash_does_not_shadow_or_get_shadowed_by_glm_5_3(calc):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    glm53 = calc.calculate_granular_cost("glm-5.3", usage, "chat")["total"]
    glm53flash = calc.calculate_granular_cost("glm-5.3-flash", usage, "chat")["total"]
    assert glm53flash == pytest.approx(0.000075 + 0.00025)
    assert glm53flash != pytest.approx(glm53)


def test_grok_4_6_does_not_shadow_or_get_shadowed_by_grok_4(calc):
    """Before this entry existed, 'grok-4.6' resolved to the older 'grok-4'
    key ($3/$15 per 1M) instead of xAI's actual $2/$6 per 1M rate."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    grok4 = calc.calculate_granular_cost("grok-4", usage, "chat")["total"]
    grok46 = calc.calculate_granular_cost("grok-4.6", usage, "chat")["total"]
    assert grok4 == pytest.approx(0.003 + 0.015)
    assert grok46 == pytest.approx(0.002 + 0.006)
    assert grok46 != pytest.approx(grok4)


def test_gemini_flash_latest_tracks_gemini_3_7_flash(calc):
    """gemini-flash-latest was repointed to Gemini 3.7 Flash on 2026-08-13; the
    stored price must track the new target, not the stale 2026-05-19 rate the
    alias previously carried."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    latest = calc.calculate_granular_cost("gemini-flash-latest", usage, "chat")["total"]
    flash37 = calc.calculate_granular_cost("gemini-3.7-flash", usage, "chat")["total"]
    assert latest == pytest.approx(flash37)


def test_qwen38_27b_is_not_shadowed_by_qwen38_max(calc):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    max_ = calc.calculate_granular_cost("qwen3.8-max", usage, "chat")["total"]
    b27 = calc.calculate_granular_cost("qwen3.8-27b", usage, "chat")["total"]
    assert b27 == pytest.approx(0.0004 + 0.003)
    assert b27 != pytest.approx(max_)


def test_grok_imagine_image_2_0_price(calc):
    usage = {"size": "per_image", "quality": "standard", "n": 1}
    cost = calc.calculate_cost("grok-imagine-image-2.0", usage, "image")
    assert cost == pytest.approx(0.04)
    alias_cost = calc.calculate_cost("xai/grok-imagine-image-2.0", usage, "image")
    assert alias_cost == pytest.approx(0.04)


# --- deprecation registry -------------------------------------------------
# A deprecated model still has a real price and still bills, so it must stay
# "table" rather than looking unpriced. What the flag adds is a time signal:
# the id keeps working right up until the provider withdraws it.
DEPRECATED_MODELS = [
    ("moonshot/moonshot-v1-128k", "chat"),
    ("moonshot/moonshot-v1-8k", "chat"),
    ("assemblyai/slam-1", "audio"),
    ("deepgram/nova-2", "audio"),
    ("deepgram/enhanced", "audio"),
    ("gpt-3.5-turbo-0301", "chat"),
]

ACTIVE_MODELS = [
    ("gpt-4o-mini", "chat"),
    ("claude-opus-5", "chat"),
    ("deepgram/nova-3", "audio"),
    ("elevenlabs/scribe_v1", "audio"),
    ("muse-glimmer-30b", "chat"),
]


@pytest.mark.parametrize("model,call_type", DEPRECATED_MODELS)
def test_deprecated_models_report_a_reason(calc, model, call_type):
    reason = calc.deprecation(model, call_type)
    assert reason, f"{model} should be flagged deprecated"
    assert len(reason) > 20, "reason should say why and what to migrate to"


@pytest.mark.parametrize("model,call_type", ACTIVE_MODELS)
def test_active_models_are_not_flagged(calc, model, call_type):
    assert calc.deprecation(model, call_type) is None


@pytest.mark.parametrize("model,call_type", DEPRECATED_MODELS)
def test_deprecated_models_still_price(calc, model, call_type):
    """Deprecation must not zero the price - these still cost real money."""
    assert calc.pricing_source(model, call_type) == "table"


def test_deprecated_registry_is_not_a_pricing_category(calc):
    """The registry is keyed by pricing key, not model name. If it were indexed
    as a category, a call_type of 'deprecated' would resolve names against it."""
    assert calc.pricing_source("moonshot/moonshot-v1-8k", "deprecated") in (
        "table",
        "unpriced",
    )
    assert "deprecated" not in calc._exact_index


def test_deprecation_survives_alias_resolution(calc):
    """Lookup goes through the same alias path as pricing, so a prefixed id and
    the key it resolves to must agree."""
    assert calc.deprecation("deepgram/nova-2-phonecall", "audio")


def test_unknown_model_is_not_flagged(calc):
    assert calc.deprecation("some-model-that-does-not-exist-xyz", "chat") is None


# --- audio price units ----------------------------------------------------
# A bare number cannot say what it is per. Text-to-speech bills per character
# and transcription per second, and storing both as an undifferentiated float
# is what let 42 entries sit at per-minute against a per-second contract.
AUDIO_UNIT_CASES = [
    ("elevenlabs/scribe_v1", {"seconds": 3600}, 0.21996, "per_second"),
    # $0.08 since ElevenLabs cut v2 Multilingual from $0.10 (checked 2026-11-06).
    ("eleven_multilingual_v2", {"characters": 1000}, 0.08, "per_1k_chars"),
    ("deepgram/nova-3", {"seconds": 60}, 0.0077, "per_second"),
    ("deepgram/aura-asteria-en", {"characters": 1000}, 0.015, "per_1k_chars"),
    ("assemblyai/best", {"seconds": 3600}, 0.21, "per_second"),
    # Split input/output token rates (OpenAI: $2.50/1M in, $10/1M out).
    (
        "gpt-4o-transcribe",
        {"input_tokens": 1000, "output_tokens": 100},
        0.0035,
        "per_1k_input_tokens",
    ),
    (
        "gpt-4o-mini-tts",
        {"input_tokens": 100, "output_tokens": 1000},
        0.01206,
        "per_1k_output_tokens",
    ),
]


def test_split_rate_audio_entry_refuses_when_a_side_is_missing(calc):
    """Pricing only the input of a transcription would read as the whole bill."""
    assert calc.calculate_cost("gpt-4o-transcribe", {"input_tokens": 1000}, "audio") == 0.0
    assert calc.calculate_cost("gpt-4o-transcribe", {"tokens": 1000}, "audio") == 0.0


def test_split_rate_audio_entry_prices_modality_rates_with_side_fallback():
    calc = CostCalculator()  # its own: this test adds an entry
    calc.pricing_data["audio"]["test/split"] = {
        "per_1k_input_tokens": 1.0,
        "per_1k_input_audio_tokens": 3.0,
        "per_1k_output_tokens": 2.0,
    }
    usage = {
        "input_tokens": 3000,
        "input_audio_tokens": 1000,
        "input_text_tokens": 1000,
        "output_tokens": 1000,
    }
    # audio 1k*3 + text 1k*1 (side rate) + 1k uncovered input *1 + output 1k*2
    assert calc.calculate_cost("test/split", usage, "audio") == pytest.approx(3 + 1 + 1 + 2)


@pytest.mark.parametrize("model,usage,expected,unit", AUDIO_UNIT_CASES)
def test_audio_declared_units_price_correctly(calc, model, usage, expected, unit):
    assert calc.calculate_cost(model, usage, "audio") == pytest.approx(expected, rel=1e-4)
    key = calc._normalize_model_name(model, "audio")
    assert unit in calc.pricing_data["audio"][key], f"{model} should declare {unit}"


@pytest.mark.parametrize(
    "model,wrong_usage",
    [
        ("elevenlabs/scribe_v1", {"characters": 1000}),  # per-second model billed by character
        ("eleven_multilingual_v2", {"seconds": 3600}),  # per-character model billed by second
        ("deepgram/nova-3", {"characters": 5000}),
    ],
)
def test_audio_unit_mismatch_refuses_rather_than_guessing(calc, model, wrong_usage):
    """The whole point of declaring the unit. Converting seconds to characters is
    not possible, so a silent answer here would be a plausible wrong number -
    exactly the shape of the 60x error this replaces."""
    assert calc.calculate_cost(model, wrong_usage, "audio") == 0.0


def test_every_audio_entry_declares_a_unit_or_is_a_known_legacy(calc):
    """New entries must declare a unit. The remaining bare floats are vendors
    whose billing unit was never established, and are listed explicitly so the
    set cannot grow silently."""
    LEGACY_UNVERIFIED = {
        "cartesia/sonic-2",
        "cartesia/sonic-english",
        "cartesia/sonic-multilingual",
        "gemini-live-2.5-flash-preview-native-audio",
        "hume/evi-2",
        "playht/Play3.0-mini",
        "playht/PlayDialog",
    }
    undeclared = {k for k, v in calc.pricing_data["audio"].items() if not isinstance(v, dict)}
    assert (
        undeclared <= LEGACY_UNVERIFIED
    ), f"audio entries without a declared unit: {sorted(undeclared - LEGACY_UNVERIFIED)}"


def test_legacy_float_entries_still_price(calc):
    """Backwards compatibility: a bare number still works, including for custom
    pricing supplied by users, and keeps the old inferred-unit behaviour."""
    assert calc.calculate_cost("hume/evi-2", {"seconds": 60}, "audio") > 0


# --- prices_checked -------------------------------------------------------
# Records when a price was last confirmed against the vendor's own page. Absence
# means "never verified here", not "correct" - most of the table is inherited
# from an upstream aggregate, which this week's audit showed can be stale by a
# model generation, transposed between tiers, or off by 2.5x.
VENDOR_VERIFIED = [
    ("elevenlabs/scribe_v1", "audio"),
    ("eleven_multilingual_v2", "audio"),
    ("deepgram/nova-3", "audio"),
    ("deepgram/aura-asteria-en", "audio"),
    ("assemblyai/best", "audio"),
    ("fireworks/whisper-v3", "audio"),
    ("deepseek-v4-flash", "chat"),
    ("muse-glimmer-30b", "chat"),
    ("claude-opus-5-5", "chat"),
    ("gpt-6-sol", "chat"),
    ("gpt-6-luna", "chat"),
    ("grok-4.6", "chat"),
    ("grok-4.7", "chat"),
]


@pytest.mark.parametrize("model,call_type", VENDOR_VERIFIED)
def test_verified_prices_carry_a_date(calc, model, call_type):
    from datetime import date

    stamped = calc.price_checked(model, call_type)
    assert stamped, f"{model} was verified against a vendor page and should say when"
    date.fromisoformat(stamped)  # must be a parseable ISO date


def test_unverified_prices_report_none_rather_than_a_guess(calc):
    """None is the honest answer for an inherited number. Stamping everything
    with today's date would make the audit worse than having no dates at all."""
    assert calc.price_checked("gpt-4o-mini", "chat") is None


def test_stale_prices_surfaces_the_unverified_majority(calc):
    stale = calc.stale_prices()
    never = [k for k, d in stale if d is None]
    assert len(never) > 1000, "most of the table has never been vendor-verified"
    assert "gpt-4o-mini" in never
    # Anything checked this week is not stale.
    assert not any(k == "elevenlabs/scribe_v1" for k, _ in stale)


def test_stale_prices_can_exclude_the_unverified(calc):
    aged_only = calc.stale_prices(include_unverified=False)
    assert all(d is not None for _, d in aged_only)


def test_stale_prices_honours_the_age_cutoff(calc):
    """A zero-day cutoff makes even this week's checks stale, which proves the
    date is actually being compared rather than ignored."""
    everything = calc.stale_prices(older_than_days=0, include_unverified=False)
    assert any(k == "elevenlabs/scribe_v1" for k, _ in everything)


def test_metadata_registries_are_not_pricing_categories(calc):
    """Both prices_checked and deprecated are keyed by pricing key. Indexing
    either as a category would let a matching call_type resolve against it."""
    for key in ("prices_checked", "deprecated"):
        assert key not in calc._exact_index
        assert key not in calc._substr_index


def test_fable_5_1_uses_the_reduced_cache_hit_multiplier(calc):
    """Fable 5.1 prices cache hits at 0.025x base input, not the usual 0.1x.

    Anthropic documents $0.25/1M for Fable 5.1 and Mythos 5.1 against $10/1M
    base input; every other model uses 0.1x. Applying the standard multiplier
    here would over-bill cached reads four-fold.
    """
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cache_read_input_tokens": 1_000_000}
    costs = calc.calculate_granular_cost("claude-fable-5-1", usage, "chat")
    assert costs["cache_read"] == pytest.approx(0.25)
    assert costs["total"] == pytest.approx(0.25)


def test_fable_5_1_regional_profile_costs_ten_percent_more(calc):
    """The regional endpoint must be strictly dearer than the global one."""
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 200_000}
    glob = calc.calculate_granular_cost("global.anthropic.claude-fable-5-1", usage, "chat")
    regional = calc.calculate_granular_cost("us.anthropic.claude-fable-5-1", usage, "chat")
    assert regional["total"] == pytest.approx(glob["total"] * 1.1)


def test_gemini_3_8_flash_is_priced_not_guessed(calc):
    """Before this entry existed the name fell through to the local-model
    heuristic, which read the version "3.8" as a parameter count and invented
    a price roughly ten times too low."""
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 200_000}
    costs = calc.calculate_granular_cost("gemini-3.8-flash", usage, "chat")
    assert costs["total"] == pytest.approx(1.5)


# Anthropic prices regional and multi-region endpoints at a 10% premium over the
# global endpoint, for Claude Sonnet 4.5, Haiku 4.5, Opus 4.5 "and all future
# models". The table only applied it to `eu.` for a while, so US, AU and JP
# callers on Bedrock and Vertex were under-billed by 10% on Opus 5 and Sonnet 5.
REGIONAL_PREMIUM_FAMILIES = [
    "claude-opus-5",
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "claude-fable-5-1",
]
PRICE_FIELDS = ("promptPrice", "completionPrice", "cacheReadPrice", "cacheWritePrice")


@pytest.mark.parametrize("family", REGIONAL_PREMIUM_FAMILIES)
@pytest.mark.parametrize("region", ["us", "eu", "au", "jp"])
@pytest.mark.parametrize("sep", [".", "-"])
def test_regional_endpoint_carries_the_ten_percent_premium(calc, family, region, sep):
    """Every regional alias must be exactly 1.1x its global counterpart."""
    table = calc.pricing_data["chat"]
    global_key = next(
        (k for k in (f"global.anthropic.{family}", f"global-anthropic-{family}") if k in table),
        None,
    )
    assert global_key, f"no global endpoint entry for {family}"

    regional_key = (
        f"{region}{sep}anthropic{sep}{family}" if sep == "." else f"{region}-anthropic-{family}"
    )
    assert (
        regional_key in table
    ), f"{regional_key} is missing, so it falls back to the global price and under-bills by 10%"

    base, regional = table[global_key], table[regional_key]
    for field in PRICE_FIELDS:
        if field in base:
            assert regional.get(field) == pytest.approx(
                base[field] * 1.1
            ), f"{regional_key}.{field} is not a 10% premium over {global_key}.{field}"


def test_global_endpoint_is_not_charged_the_premium(calc):
    """The global endpoint and the bare model id stay at base price."""
    table = calc.pricing_data["chat"]
    for family in REGIONAL_PREMIUM_FAMILIES:
        bare = next((k for k in (family, f"anthropic.{family}") if k in table), None)
        global_key = next(
            (k for k in (f"global.anthropic.{family}", f"global-anthropic-{family}") if k in table),
            None,
        )
        if bare and global_key:
            assert table[global_key]["promptPrice"] == pytest.approx(table[bare]["promptPrice"])


# --- September 2026: GPT-5.6 family + GPT-6 Astra -----------------------------
# Reported by the platform team: Codex traffic rendered as unpriced because no
# 5.6 entry existed. Names containing "gpt-5.6" previously fell through the
# longest-substring lookup to plain "gpt-5" and billed $1.25/1M instead of the
# real rate, which is a silent 3.2x under-bill on Sol and a 6x over-bill on Luna.
GPT_56_FAMILY = [
    ("gpt-5.6", 0.004, 0.02),
    ("gpt-5-6", 0.004, 0.02),
    ("gpt-5.6-luna", 0.0002, 0.0012),
    ("gpt-5-6-luna", 0.0002, 0.0012),
    ("gpt-5.6-sol", 0.004, 0.02),
    ("gpt-5-6-sol", 0.004, 0.02),
    ("gpt-5.6-terra", 0.002, 0.012),
    ("gpt-5-6-terra", 0.002, 0.012),
    ("gpt-6-astra", 0.01, 0.05),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", GPT_56_FAMILY)
def test_gpt_5_6_family_priced(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)


# Over 97% of this family's input tokens are cache reads in production, so a
# missing cacheReadPrice swings the bill by ~27x on identical traffic. The rate
# has to be present AND applied, not merely present.
GPT_56_CACHE_RATES = [
    ("gpt-5.6-luna", 0.00002, 0.00025),
    ("gpt-5-6-luna", 0.00002, 0.00025),
    ("gpt-5.6-sol", 0.0004, 0.005),
    ("gpt-5.6-terra", 0.0002, 0.0025),
    ("gpt-6-astra", 0.001, 0.0125),
]


@pytest.mark.parametrize("model,cache_read,cache_write", GPT_56_CACHE_RATES)
def test_gpt_5_6_family_cache_rates_applied(calc, model, cache_read, cache_write):
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 1000,
    }
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["cache_read"] == pytest.approx(cache_read)
    assert costs["cache_write"] == pytest.approx(cache_write)


# The provider-prefixed spellings resellers and gateways emit must reach the 5.6
# entry rather than collapsing onto "gpt-5".
GPT_56_ROUTING = [
    ("azure/gpt-5.6-luna", "gpt-5.6-luna"),
    ("openai/gpt-5.6-sol", "gpt-5.6-sol"),
    ("global.openai.gpt-5.6-terra", "gpt-5.6-terra"),
    ("databricks-gpt-5-6-luna", "gpt-5-6-luna"),
    ("openai/gpt-6-astra", "gpt-6-astra"),
    ("gpt-6-astra-pro", "gpt-6-astra"),
]


@pytest.mark.parametrize("requested,expected_key", GPT_56_ROUTING)
def test_gpt_5_6_routing_not_shadowed_by_gpt_5(calc, requested, expected_key):
    resolved = calc._resolve_model_key(requested, "chat")
    assert resolved == expected_key, (
        f"{requested} resolved to {resolved}; falling back to a shorter key "
        "bills this family at the wrong rate"
    )


# --- September 2026 release-day catch-up ------------------------------------
# Official release/pricing pages confirm these three additions on Sep 21-22.
# GPT-6 Terra is intentionally absent: OpenAI's current GPT-6 family lists
# Astra, Sol, and Luna; GPT-5.6 Terra is a different, already-priced model.
SEPTEMBER_22_MODELS = [
    ("claude-opus-5-5", 0.004, 0.02),
    ("claude-opus-5.5", 0.004, 0.02),
    ("gpt-6-sol", 0.002, 0.01),
    ("gpt-6-luna", 0.0001, 0.0005),
    ("grok-4.7", 0.002, 0.006),
    ("grok-4-7", 0.002, 0.006),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", SEPTEMBER_22_MODELS)
def test_september_22_models_priced(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)


SEPTEMBER_22_CACHE_RATES = [
    ("claude-opus-5-5", 0.0002, 0.005),
    ("claude-opus-5.5", 0.0002, 0.005),
    ("gpt-6-sol", 0.0002, 0.0025),
    ("gpt-6-luna", 0.00001, 0.000125),
    ("grok-4.7", 0.0005, None),
]


@pytest.mark.parametrize("model,cache_read,cache_write", SEPTEMBER_22_CACHE_RATES)
def test_september_22_cache_rates(calc, model, cache_read, cache_write):
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 1000,
    }
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["cache_read"] == pytest.approx(cache_read)
    if cache_write is None:
        assert costs["cache_write"] == 0.0
    else:
        assert costs["cache_write"] == pytest.approx(cache_write)


def test_gpt_6_terra_is_not_fabricated(calc):
    assert calc._normalize_model_name("gpt-6-terra", "chat") is None


# The dotted spelling is what callers actually send. It carried base prices but
# no cacheReadPrice, while its dashed twin had one, so an identical request
# billed cache reads at the full prompt rate depending only on how the model
# name happened to be punctuated.
DOTTED_ALIASES_NEEDING_CACHE_READ = [
    ("gpt-5.5", 0.0005),
    ("gpt-5.4", 0.00025),
    ("gpt-5.2", 0.000175),
    ("gpt-5.1", 0.000125),
    ("gpt-4.1", 0.0005),
    ("gemini-2.5-pro", 0.000125),
]


@pytest.mark.parametrize("model,cache_read", DOTTED_ALIASES_NEEDING_CACHE_READ)
def test_dotted_alias_carries_cache_read_price(calc, model, cache_read):
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cache_read_input_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["cache_read"] == pytest.approx(cache_read)


# Anthropic models all support prompt caching. An entry without a cache write
# rate silently under-bills every cache_creation token it sees.
ANTHROPIC_CACHE_RATES = [
    ("claude-sonnet-5", 0.0002, 0.0025),
    ("claude-sonnet-5-20260630", 0.0002, 0.0025),
    ("claude-fable-5", 0.001, 0.0125),
    ("claude-haiku-4-5", 0.0001, 0.00125),
    ("claude-opus-4-5", 0.0005, 0.00625),
    ("claude-sonnet-4-5", 0.0003, 0.00375),
]


@pytest.mark.parametrize("model,cache_read,cache_write", ANTHROPIC_CACHE_RATES)
def test_anthropic_cache_rates_present(calc, model, cache_read, cache_write):
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 1000,
    }
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["cache_read"] == pytest.approx(cache_read)
    assert costs["cache_write"] == pytest.approx(cache_write)


# Pre-existing zero-valued cache prices, recorded so the set cannot grow.
#
# These are import artifacts: models.dev reports cache_write as ABSENT for the
# GLM family across nearly every provider, and a zero landed here instead. They
# are deliberately not "fixed" by deleting the field, because absent and zero
# mean different things to a downstream consumer -- absent commonly falls back
# to the prompt rate, so removing a zero silently changes a bill from nothing to
# full price on data we do not actually have. Resolving these needs a real
# vendor rate, not a schema edit.
KNOWN_ZERO_CACHE_PRICES = frozenset(
    {
        ("glm-4-5", "cacheWritePrice"),
        ("glm-4-5-air", "cacheWritePrice"),
        ("glm-4-6", "cacheWritePrice"),
        ("glm-4-7", "cacheWritePrice"),
        ("glm-4-7-flashx", "cacheWritePrice"),
        ("glm-4.5", "cacheWritePrice"),
        ("glm-4.5-air", "cacheWritePrice"),
        ("glm-4.6", "cacheWritePrice"),
        ("glm-4.7", "cacheWritePrice"),
        ("glm-4.7-flashx", "cacheWritePrice"),
        ("glm-5-1", "cacheWritePrice"),
        ("glm-5-2", "cacheWritePrice"),
        ("glm-5-3", "cacheWritePrice"),
        ("glm-5.3", "cacheWritePrice"),
        ("glm-5-3-flash", "cacheWritePrice"),
        ("glm-5.3-flash", "cacheWritePrice"),
        ("gpt-3-5-turbo", "cacheReadPrice"),
        ("zai-glm-4-7", "cacheWritePrice"),
        ("zai-glm-4.7", "cacheWritePrice"),
        ("glm-5.3-flashx", "cacheWritePrice"),
        ("zai/glm-5.3-flashx", "cacheWritePrice"),
        ("zhipuai/glm-5.3-flashx", "cacheWritePrice"),
    }
)


def test_zero_valued_cache_prices_do_not_spread(calc):
    """A zero cache rate bills cached tokens at nothing, so a sweep must never
    propagate one onto a model that currently has no rate at all."""
    offenders = {
        (key, field)
        for key, entry in calc.pricing_data["chat"].items()
        for field in ("cacheReadPrice", "cacheWritePrice")
        if field in entry and not entry[field]
    }
    new = offenders - KNOWN_ZERO_CACHE_PRICES
    assert not new, f"new zero-valued cache prices bill cached tokens at nothing: {sorted(new)}"


# The tier threshold in a note must be the vendor's actual token count, written
# exactly. It was previously rendered as "Above 200K context" for the whole
# GPT-5.x/5.6 family because the generator took the label from models.dev's
# fixed `context_over_200k` FIELD NAME rather than from `tiers[].tier.size`.
# That field name sits alongside real thresholds of 256000, 262144, 272000,
# 272001, 512000 and 524288, so it names nothing. A consumer read the prose and
# nearly repriced a quarter of a month's tokens against a threshold that does
# not exist.
TIER_THRESHOLDS = [
    ("gpt-5-6", 272000),
    ("gpt-5-6-luna", 272000),
    ("gpt-5-6-sol", 272000),
    ("gpt-5-6-terra", 272000),
    ("gpt-6-astra", 272000),
    ("gpt-5-5", 272000),
    ("gpt-5-4", 272000),
    ("qwen3-7-plus", 256000),
    ("gpt-6.1-terra", 272000),
    ("claude-haiku-5-5", 100000),
]


@pytest.mark.parametrize("model,threshold", TIER_THRESHOLDS)
def test_tier_threshold_is_exact_not_a_paraphrase(calc, model, threshold):
    note = calc.pricing_data["chat"][model].get("note", "")
    assert f"Above {threshold} tokens of context" in note, (
        f"{model} must state its real tier threshold ({threshold}); " f"note reads: {note[:160]}"
    )
    assert "Above 200K context" not in note, (
        f"{model} states a rounded 200K threshold that is not the vendor's actual "
        f"{threshold}-token boundary"
    )


# --- September 2026 sweep (monthly maintenance, run 2026-10-03) -------------
# models.dev + first-party vendor docs, first-party-developer and
# major-cloud-reseller providers only. Prices below are per-1k-token.
SEPTEMBER_2026_MODELS = [
    # Claude Sonnet 5.5 (2026-09-28) - the prior sweep (1.29.0) priced Opus 5.5
    # and the GPT-6 Astra/Luna/Sol family but Sonnet 5.5 shipped a week later
    # and was never added; every alias below fell through to Claude Sonnet 5
    # (a different, older model) until this entry existed.
    ("claude-sonnet-5-5", 0.002, 0.01),
    ("claude-sonnet-5.5", 0.002, 0.01),
    ("anthropic.claude-sonnet-5-5", 0.002, 0.01),
    ("global.anthropic.claude-sonnet-5-5", 0.002, 0.01),
    # GPT-6.1 Sol (2026-09-29).
    ("gpt-6.1-sol", 0.002, 0.01),
    ("gpt-6-1-sol", 0.002, 0.01),
    ("global.openai.gpt-6.1-sol", 0.002, 0.01),
    # Bedrock/Azure regional (non-global) endpoints carry a 10 percent premium,
    # same pattern already established for Fable 5.1.
    ("us.openai.gpt-6.1-sol", 0.0022, 0.011),
    ("openai.gpt-6.1-sol", 0.0022, 0.011),
    # Claude Opus 5.5 Bedrock regional premium - added in the prior sweep for
    # the bare/dotted ids only; the regional endpoints were missing entirely,
    # so a us./eu./au./jp. call was silently billed at the global (10% lower)
    # rate. Claude Sonnet 5.5 is not affected: models.dev lists no regional
    # Bedrock pricing for it as of this sweep.
    ("us.anthropic.claude-opus-5-5", 0.0044, 0.022),
    ("eu.anthropic.claude-opus-5-5", 0.0044, 0.022),
    ("au.anthropic.claude-opus-5-5", 0.0044, 0.022),
    ("jp.anthropic.claude-opus-5-5", 0.0044, 0.022),
    # Same regional-premium gap for GPT-6 Astra/Luna/Sol (bare "openai."
    # Bedrock prefix and "us." both carry the premium; "global." does not).
    ("openai.gpt-6-astra", 0.011, 0.055),
    ("us.openai.gpt-6-astra", 0.011, 0.055),
    ("global.openai.gpt-6-astra", 0.01, 0.05),
    ("openai.gpt-6-luna", 0.00011, 0.00055),
    ("us.openai.gpt-6-luna", 0.00011, 0.00055),
    ("global.openai.gpt-6-luna", 0.0001, 0.0005),
    ("openai.gpt-6-sol", 0.0022, 0.011),
    ("us.openai.gpt-6-sol", 0.0022, 0.011),
    ("global.openai.gpt-6-sol", 0.002, 0.01),
    # Grok 4.7 Bedrock regional premium.
    ("us.xai.grok-4.7", 0.0022, 0.0066),
    ("us-xai-grok-4-7", 0.0022, 0.0066),
    # GLM-5.3 FlashX (2026-09-18) - without this entry the FlashX id fell
    # through to the more expensive plain GLM-5.3 price.
    ("glm-5.3-flashx", 0.00037, 0.00125),
    ("zai/glm-5.3-flashx", 0.00037, 0.00125),
    ("zhipuai/glm-5.3-flashx", 0.00037, 0.00125),
    # Xiaomi MiMo V2.6 family (2026-09-21/22).
    ("mimo-v2.6-flash", 0.00014, 0.00028),
    ("mimo-v2.6-pro", 0.000435, 0.00087),
    ("mimo-v2.6-pro-ultraspeed", 0.00435, 0.0087),
    ("xiaomi/mimo-v2.6-pro", 0.000435, 0.00087),
    # Meta Muse Spark 1.3 (2026-09-02).
    ("muse-spark-1.3", 0.00125, 0.00425),
    ("muse-spark-1.3-contributor", 0.0001, 0.0002),
    # StepFun Step-5 Preview (2026-09-16).
    ("step-5-preview", 0.000959, 0.002741),
    # Alibaba Qwen3.8 Omni Flash (2026-09-17).
    ("qwen3.8-omni-flash", 0.00015, 0.00047),
    ("qwen3-8-omni-flash", 0.00015, 0.00047),
    # Fireworks Ember-1 (2026-09-22), Fireworks-exclusive.
    ("ember-1", 0.003, 0.015),
    ("accounts/fireworks/models/ember-1", 0.003, 0.015),
    # DeepSeek V4.1 Flash (2026-09-10) - renamed/repriced from DeepSeek V4
    # Flash under the SAME canonical_model_id. First-party DeepSeek pricing
    # ($0.15/$0.6 per 1M) wins over every reseller's markup ($0.3/$1.2 per 1M).
    ("deepseek-flash", 0.00015, 0.0006),
    ("deepseek-v4.1-flash", 0.00015, 0.0006),
    ("deepseek-v4-1-flash", 0.00015, 0.0006),
    ("deepseek-ai/DeepSeek-V4.1-Flash", 0.00015, 0.0006),
    ("accounts/fireworks/models/deepseek-v4p1-flash", 0.00015, 0.0006),
    # The repriced ids themselves.
    ("deepseek-v4-flash", 0.00015, 0.0006),
    ("deepseek-v4-flash-vision-exp", 0.00015, 0.0006),
    # Baseten's "Fast" variant is a distinct SKU with its own vendor price -
    # it must NOT silently inherit the regular Flash price.
    ("deepseek-ai/DeepSeek-V4.1-Flash-Fast", 0.0006, 0.0024),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", SEPTEMBER_2026_MODELS)
def test_september_2026_models_priced(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["total"] == pytest.approx(prompt_price + completion_price)


@pytest.mark.parametrize(
    "requested,expected_key",
    [
        # Novel dated snapshots must route to the new family, not collapse
        # onto a shorter sibling (sonnet-5-5 must not collapse onto
        # sonnet-5, and the GPT-6.1 Sol dashed form must not collapse onto
        # gpt-6-sol).
        ("claude-sonnet-5-5-20260928", "claude-sonnet-5-5"),
        ("gpt-6-1-sol-2026-09-29", "gpt-6-1-sol"),
        ("mimo-v2.6-pro-ultraspeed-preview", "mimo-v2.6-pro-ultraspeed"),
        ("glm-5.3-flashx-20260918", "glm-5.3-flashx"),
        ("deepseek-v4.1-flash-20260910", "deepseek-v4.1-flash"),
        # A regional Bedrock profile must not collapse onto the global rate.
        ("bedrock/us.anthropic.claude-opus-5-5", "us.anthropic.claude-opus-5-5"),
        ("bedrock/global.openai.gpt-6-astra", "global.openai.gpt-6-astra"),
    ],
)
def test_september_2026_snapshot_alias_routing(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


@pytest.mark.parametrize(
    "model,prompt_price,completion_price",
    [
        # DigitalOcean's own literal ids carry the global/base rate, not the
        # Bedrock regional premium. A dashed alias for the premium Bedrock id
        # (same string, no region prefix) would collide with DigitalOcean's
        # identical dashed id and silently overbill it, so no such alias
        # exists; these must fall through to the base price.
        ("openai-gpt-6-astra", 0.01, 0.05),
        ("openai-gpt-6-luna", 0.0001, 0.0005),
        ("openai-gpt-6-sol", 0.002, 0.01),
        ("openai-gpt-6-1-sol", 0.002, 0.01),
    ],
)
def test_digitalocean_openai_dashed_ids_keep_base_price(
    calc, model, prompt_price, completion_price
):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)


# --- GPT-6.3 Astra (released 2026-12-11) -------------------------------------
# developers.openai.com/api/docs/pricing, checked 2026-12-12: the same rates as
# GPT-6.2 Astra ($8/$40, cache read $0.40, 30-minute cache write $10), and a
# healthcare configuration at the same price. Before this row a "6.3" name was
# unpriced (the lookup rule never bills a new version at an older one's price).
# The page lists no GPT-6.3 Sol, Luna or Terra, so none is added.
GPT_6_3_MODELS = [
    ("gpt-6.3-astra", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6-3-astra", 0.008, 0.04, 0.0004, 0.01),
    ("openai/gpt-6.3-astra", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6.3-astra-healthcare", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6-3-astra-healthcare", 0.008, 0.04, 0.0004, 0.01),
    ("openai/gpt-6.3-astra-healthcare", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6.2-astra", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6-astra", 0.01, 0.05, 0.001, 0.0125),
]


@pytest.mark.parametrize(
    "model,prompt_price,completion_price,cache_read,cache_write", GPT_6_3_MODELS
)
def test_gpt_6_3_priced(calc, model, prompt_price, completion_price, cache_read, cache_write):
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 1000,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 1000,
    }
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["cache_read"] == pytest.approx(cache_read)
    assert costs["cache_write"] == pytest.approx(cache_write)
    plain = calc.calculate_granular_cost(
        model, {"prompt_tokens": 1000, "completion_tokens": 0}, "chat"
    )
    assert plain["prompt"] == pytest.approx(prompt_price)


@pytest.mark.parametrize(
    "requested,expected_key",
    [
        ("gpt-6.3-astra-2026-12-11", "gpt-6.3-astra"),
        ("gpt-6.3-astra-healthcare-2026-12-11", "gpt-6.3-astra-healthcare"),
    ],
)
def test_gpt_6_3_snapshot_routes_to_its_own_row(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


@pytest.mark.parametrize("name", ["gpt-6.3-sol", "gpt-6.3-luna", "gpt-6.3-terra"])
def test_gpt_6_3_siblings_the_vendor_has_not_listed_stay_unpriced(calc, name):
    """A 6.3 sibling OpenAI has not priced must not borrow a 6.x row."""
    costs = calc.calculate_granular_cost(
        name, {"prompt_tokens": 1000, "completion_tokens": 1000}, "chat"
    )
    assert costs["total"] == 0


# --- Claude Opus 5.6 and Sonnet 5.6 (released 2026-12-21), Gemini Helium,
# DeepSeek-V4.1-Flash-1214 ---------------------------------------------------
# platform.claude.com pricing and model pages, aistudio.google.com/docs/pricing
# and api-docs.deepseek.com/quick_start/pricing, all checked 2026-12-22.
# Opus 5.6 and Sonnet 5.6 keep the 5.5 rates; Helium keeps Gemini 4 Hydrogen's;
# Flash 1214 keeps the Flash price. A "5.6" name must never fall back to a 5 or
# 5.5 row, and the 5.5 rows must not move.
DECEMBER_2026_MODELS = [
    ("claude-opus-5-6", 0.004, 0.02, 0.0002, 0.005),
    ("claude-opus-5.6", 0.004, 0.02, 0.0002, 0.005),
    ("global.anthropic.claude-opus-5-6", 0.004, 0.02, 0.0002, 0.005),
    ("anthropic.claude-opus-5-6", 0.004, 0.02, 0.0002, 0.005),
    ("us.anthropic.claude-opus-5-6", 0.0044, 0.022, 0.00022, 0.0055),
    ("eu-anthropic-claude-opus-5-6", 0.0044, 0.022, 0.00022, 0.0055),
    ("claude-opus-5-6-fast", 0.008, 0.04, 0.0004, 0.01),
    ("claude-sonnet-5-6", 0.002, 0.01, 0.0001, 0.0025),
    ("claude-sonnet-5.6", 0.002, 0.01, 0.0001, 0.0025),
    ("global.anthropic.claude-sonnet-5-6", 0.002, 0.01, 0.0001, 0.0025),
    ("jp.anthropic.claude-sonnet-5-6", 0.0022, 0.011, 0.00011, 0.00275),
    ("claude-opus-5-5", 0.004, 0.02, 0.0002, 0.005),
    ("claude-sonnet-5-5", 0.002, 0.01, 0.0001, 0.0025),
    ("claude-opus-5", 0.005, 0.025, 0.0005, 0.00625),
]


@pytest.mark.parametrize(
    "model,prompt_price,completion_price,cache_read,cache_write", DECEMBER_2026_MODELS
)
def test_claude_5_6_priced(calc, model, prompt_price, completion_price, cache_read, cache_write):
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 1000,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 1000,
    }
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["cache_read"] == pytest.approx(cache_read)
    assert costs["cache_write"] == pytest.approx(cache_write)
    plain = calc.calculate_granular_cost(
        model, {"prompt_tokens": 1000, "completion_tokens": 0}, "chat"
    )
    assert plain["prompt"] == pytest.approx(prompt_price)


@pytest.mark.parametrize(
    "model,prompt_price,completion_price,cache_read",
    [
        ("gemini-helium", 0.0015, 0.0075, 0.000075),
        ("gemini/gemini-helium", 0.0015, 0.0075, 0.000075),
        ("deepseek-v4.1-flash-1214", 0.00015, 0.0006, 0.000003),
        ("deepseek-v4-1-flash-1214", 0.00015, 0.0006, 0.000003),
        ("deepseek-flash", 0.00015, 0.0006, 0.000003),
    ],
)
def test_helium_and_flash_1214_priced(calc, model, prompt_price, completion_price, cache_read):
    plain = calc.calculate_granular_cost(
        model, {"prompt_tokens": 1000, "completion_tokens": 1000}, "chat"
    )
    assert plain["prompt"] == pytest.approx(prompt_price)
    assert plain["completion"] == pytest.approx(completion_price)
    entry = calc.pricing_data["chat"][calc._normalize_model_name(model, "chat")]
    assert entry["cacheReadPrice"] == pytest.approx(cache_read)


@pytest.mark.parametrize(
    "requested,expected_key",
    [
        ("anthropic/claude-opus-5-6", "claude-opus-5-6"),
        ("DeepSeek-V4.1-Flash-1214", "deepseek-v4.1-flash-1214"),
    ],
)
def test_december_2026_names_route_to_their_own_rows(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


# --- November 2026 sweep -------------------------------------------------------
# New releases since the Oct 3 sweep, and existing ids that billed the wrong
# price. Vendor pricing pages are the source; models.dev only found the models.
NOVEMBER_2026_MODELS = [
    # Anthropic Claude Haiku 5.5 (2026-10-07): base tier (prompts up to 100K).
    ("claude-haiku-5-5", 0.0001, 0.0005),
    ("claude-haiku-5.5", 0.0001, 0.0005),
    ("anthropic.claude-haiku-5-5", 0.0001, 0.0005),
    ("global.anthropic.claude-haiku-5-5", 0.0001, 0.0005),
    ("us.anthropic.claude-haiku-5-5", 0.00011, 0.00055),
    ("eu.anthropic.claude-haiku-5-5", 0.00011, 0.00055),
    # Bedrock's un-prefixed and global Opus 5.5 ids billed Opus 5's $5/$25.
    ("anthropic.claude-opus-5-5", 0.004, 0.02),
    ("global.anthropic.claude-opus-5-5", 0.004, 0.02),
    ("claude-opus-5-5-fast", 0.008, 0.04),
    # OpenAI GPT-6.1 Terra (2026-10-26).
    ("gpt-6.1-terra", 0.001, 0.005),
    ("gpt-6-1-terra", 0.001, 0.005),
    ("global.openai.gpt-6.1-terra", 0.001, 0.005),
    ("us.openai.gpt-6.1-terra", 0.0011, 0.0055),
    # DigitalOcean's dashed id carries the base rate, not Bedrock's premium.
    ("openai-gpt-6-1-terra", 0.001, 0.005),
    # Google Gemini 4 Argon (2026-10-13), introductory price to 2026-11-30.
    ("gemini-4-argon", 0.002, 0.01),
    ("vertex_ai/gemini-4-argon", 0.002, 0.01),
    # Mistral Large 4 (2026-10-06) billed the old mistral-large $2/$6.
    ("mistral-large-4", 0.0007, 0.0021),
    ("mistralai/mistral-large-4-0", 0.0007, 0.0021),
    ("mistral-large-latest", 0.0007, 0.0021),
    # Moonshot Kimi K3.1 Pro (2026-10-23) billed kimi-k3's $3/$15.
    ("kimi-k3.1-pro", 0.002, 0.01),
    ("moonshotai/kimi-k3.1-pro", 0.002, 0.01),
    ("kimi-k3.1-pro-highspeed", 0.004, 0.02),
    # MiniMax M3.1 Flash (2026-10-19) billed MiniMax-M3's price.
    ("MiniMax-M3.1-Flash", 0.00015, 0.0006),
    ("minimax/minimax-m3.1-flash", 0.00015, 0.0006),
    # DeepSeek: V4 Pro's July promotion ended; Flash 1017 keeps the Flash price.
    ("deepseek-v4-pro", 0.00066, 0.00198),
    ("deepseek-flash", 0.00015, 0.0006),
    ("DeepSeek-V4.1-Flash-1017", 0.00015, 0.0006),
    ("DeepSeek-V4.1-Flash-1017-Fast", 0.0006, 0.0024),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast", 0.0006, 0.0024),
    # Inception Mercury 3 (launch discount), Mercury 2.5, Mercury Voice.
    ("mercury-3", 0.0001, 0.00035),
    ("inception/mercury-2.5", 0.0002, 0.00075),
    ("mercury-voice", 0.0002, 0.00075),
    # Meta Muse Wonder 1.0 and Muse Spark Open.
    ("muse-wonder-1.0", 0.004, 0.02),
    ("meta/muse-wonder", 0.004, 0.02),
    ("Muse-Spark-Open-816B-A42B", 0.00125, 0.00425),
    # Meituan LongCat-2.5 billed longcat-2's $0.75/$2.95.
    ("longcat-2.5", 0.0003, 0.0012),
    ("LongCat-2.5-Preview", 0.0003, 0.0012),
    # Open-weight releases at the OpenRouter rate.
    ("tencent/hy4", 0.000417, 0.0012505),
    ("nvidia/nemotron-3.5-super-vl-120b-a12b", 0.00015, 0.0005),
    ("reflection/beam-1.0-501b-a23b", 0.0003, 0.001),
    ("inclusionai/ling-3.1-flash", 0.000075, 0.000225),
    ("liquid/lfm-2.5-24b-a2b", 0.00005, 0.0007),
    # "Prime" tiers billed their base model at half the price.
    ("z-ai/glm-5.3-prime", 0.0028, 0.0088),
    ("qwen/qwen3.8-max-prime", 0.004, 0.012),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", NOVEMBER_2026_MODELS)
def test_november_2026_models_priced(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["total"] == pytest.approx(prompt_price + completion_price)


@pytest.mark.parametrize(
    "model,cache_read,cache_write",
    [
        ("claude-haiku-5-5", 0.00001, 0.000125),
        ("us.anthropic.claude-haiku-5-5", 0.000011, 0.0001375),
        ("anthropic.claude-opus-5-5", 0.0002, 0.005),
        ("gpt-6.1-terra", 0.00005, 0.00125),
        ("kimi-k3.1-pro", 0.0002, 0.002),
        ("kimi-k3.1-pro-highspeed", 0.0002, 0.004),
        ("qwen3.8-max-prime", 0.0005, 0.005),
    ],
)
def test_november_2026_cache_rates(calc, model, cache_read, cache_write):
    entry = calc.pricing_data["chat"][calc._normalize_model_name(model, "chat")]
    assert entry["cacheReadPrice"] == pytest.approx(cache_read)
    assert entry["cacheWritePrice"] == pytest.approx(cache_write)


@pytest.mark.parametrize(
    "requested,expected_key",
    [
        # A longer key of an OLDER model must not win over the new family.
        ("anthropic.claude-opus-5-5", "anthropic.claude-opus-5-5"),
        ("bedrock/global.anthropic.claude-opus-5-5", "global.anthropic.claude-opus-5-5"),
        ("mistralai/mistral-large-4-0", "mistral-large-4-0"),
        ("moonshotai/kimi-k3.1-pro-highspeed", "moonshotai/kimi-k3.1-pro-highspeed"),
        # moonshotai/Kimi-K3 is longer than kimi-k3.1-pro and contained in it.
        ("moonshotai/kimi-k3.1-pro", "moonshotai/kimi-k3.1-pro"),
        ("MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash"),
        ("LongCat-2.5-Preview", "longcat-2.5"),
        ("z-ai/glm-5.3-prime", "glm-5.3-prime"),
        ("qwen/qwen3.8-max-prime", "qwen3.8-max-prime"),
        ("inception/mercury-2.5", "mercury-2.5"),
        # A regional Bedrock profile must not collapse onto the global rate.
        ("bedrock/us.anthropic.claude-haiku-5-5", "us.anthropic.claude-haiku-5-5"),
        ("bedrock/us.openai.gpt-6.1-terra", "us.openai.gpt-6.1-terra"),
    ],
)
def test_november_2026_alias_routing(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


def test_kimi_k3_cache_read_is_the_vendor_rate(calc):
    # moonshotai/Kimi-K3 stored the $3/1M input price as its cache-read price;
    # Moonshot charges $0.30/1M for a cache hit, as the kimi-k3 key already had.
    for key in ("kimi-k3", "moonshotai/Kimi-K3"):
        assert calc.pricing_data["chat"][key]["cacheReadPrice"] == pytest.approx(0.0003)


def test_mercury_decide_is_a_decision_price(calc):
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    assert calc.calculate_cost("mercury-decide", usage, "decision") == pytest.approx(0.02)
    assert calc.pricing_source("mercury-decide", "decision") == "table"


# Image models priced per image: (model, usage, expected USD).
NOVEMBER_2026_IMAGES = [
    # OpenAI's table: gpt-image-2 portrait/landscape cost LESS than square.
    ("gpt-image-2", {"quality": "high", "size": "1024x1024"}, 0.211),
    ("gpt-image-2", {"quality": "high", "size": "1536x1024"}, 0.165),
    ("gpt-image-2", {"quality": "low", "size": "1024x1536"}, 0.005),
    # GPT Image 2.5/2.6 publish no per-image table. Since 1.46.3 the lookup rule no longer
    # lends them gpt-image-2's: per-image cost is unpriced; token costs use their chat entries.
    ("gpt-image-2.6-sunburst", {"quality": "medium", "size": "1024x1536"}, 0.0),
    # GPT Image 1 Mini and 1.5 resolved to gpt-image-1 before.
    ("gpt-image-1-mini", {"quality": "low", "size": "1024x1024"}, 0.005),
    ("gpt-image-1-mini", {"quality": "high", "size": "1536x1024"}, 0.052),
    ("gpt-image-1.5", {"quality": "high", "size": "1024x1024"}, 0.133),
    ("gpt-image-1", {"quality": "high", "size": "1024x1024"}, 0.167),
    # Nano Banana 2.1 resolved to nano-banana-2 ($0.067 at 1K) before.
    ("gemini-nano-banana-2.1", {"quality": "standard", "size": "1024x1024"}, 0.0336),
    ("gemini-nano-banana-2.1", {"quality": "batch", "size": "4096x4096"}, 0.0567),
    ("nano-banana-2", {"quality": "standard", "size": "1024x1024"}, 0.067),
    ("flux-3-image", {"quality": "standard", "size": "2048x2048"}, 0.10),
    ("flux-3-image-klein", {"quality": "standard", "size": "1024x1024"}, 0.009),
    # Flat per-image prices bill whatever the size.
    ("qwen-image-2.1-pro", {"size": "1328x1328"}, 0.035333),
    ("grok-imagine-image", {}, 0.02),
    ("black-forest-labs/FLUX.2-flex", {"quality": "standard", "width": 1000, "height": 1000}, 0.05),
]


@pytest.mark.parametrize("model,usage,expected", NOVEMBER_2026_IMAGES)
def test_november_2026_image_prices(calc, model, usage, expected):
    assert calc.calculate_cost(model, dict(usage), "image") == pytest.approx(expected)


# Audio models: (model, usage, expected USD). One minute of audio, 1M characters
# or 1M tokens, so the expected value reads as the vendor's published rate.
MINUTE, MILLION_CHARS, MILLION_TOKENS = (
    {"seconds": 60},
    {"characters": 1_000_000},
    {"tokens": 1_000_000},
)
NOVEMBER_2026_AUDIO = [
    ("gpt-live-1", MINUTE, 0.05),
    ("gpt-transcribe", MINUTE, 0.0045),
    ("gpt-realtime-whisper", MINUTE, 0.017),
    ("gpt-realtime-translate", MINUTE, 0.034),
    ("gpt-realtime-2.1", MILLION_TOKENS, 32.0),
    ("gpt-realtime-2.1-mini", MILLION_TOKENS, 10.0),
    # Split input/output rates since 1.46.5: 1M audio output tokens, the published $12.
    ("gpt-4o-mini-tts", {"input_tokens": 0, "output_tokens": 1_000_000}, 12.0),
    ("gemini-3.8-flash-tts", MILLION_TOKENS, 9.0),
    ("gemini-3.8-flash-lite-tts", MILLION_TOKENS, 6.0),
    ("gemini-2.5-flash-preview-tts", MILLION_TOKENS, 10.0),
    ("gemini-2.5-pro-preview-tts", MILLION_TOKENS, 20.0),
    ("gemini-3.5-transcribe", MINUTE, 0.005),
    ("gemini-3.8-live", MILLION_TOKENS, 3.0),
    ("grok-voice-3.0", MINUTE, 0.08),
    ("MAI-Voice-2.1", MILLION_CHARS, 22.0),
    ("MAI-Voice-2.1-Flash", MILLION_CHARS, 15.0),
    ("MAI-Transcribe-2", {"seconds": 3600}, 0.10),
    ("voxtral-mini-transcribe-3-0", MINUTE, 0.0035),
    ("voxtral-mini-tts-3-0", MILLION_CHARS, 13.0),
    ("eleven_v4", MILLION_CHARS, 80.0),
    ("eleven_v4_turbo", MILLION_CHARS, 40.0),
    ("eleven_v3_conversational", MILLION_CHARS, 40.0),
    ("eleven_multilingual_v2", MILLION_CHARS, 80.0),
    ("eleven_turbo_v2", MILLION_CHARS, 40.0),
    ("scribe_v2_medical", {"seconds": 3600}, 0.22),
    ("scribe_v2_realtime", {"seconds": 3600}, 0.39),
    ("universal-3-6-pro", {"seconds": 3600}, 0.45),
    ("assemblyai/universal-3-5-pro", {"seconds": 3600}, 0.21),
    ("speechmatics/standard", {"seconds": 3600}, 0.45),
    ("speechmatics/linden", {"seconds": 3600}, 0.30),
    ("deepgram/whisper-large", MINUTE, 0.0048),
]


@pytest.mark.parametrize("model,usage,expected", NOVEMBER_2026_AUDIO)
def test_november_2026_audio_prices(calc, model, usage, expected):
    assert calc.calculate_cost(model, dict(usage), "audio") == pytest.approx(expected)


@pytest.mark.parametrize(
    "model,prompt_price,completion_price",
    [
        ("gpt-image-2.6-sunburst", 0.005, 0.03),
        ("gpt-image-2.6-flare", 0.005, 0.03),
        ("gpt-image-2.5-sunburst", 0.005, 0.03),
        ("gpt-image-1-mini", 0.002, 0.008),
        ("MAI-Image-2.6", 0.005, 0.038),
        ("mai-image-2.6-flash", 0.00175, 0.019),
    ],
)
def test_november_2026_image_token_prices(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)


@pytest.mark.parametrize(
    "model", ["gemini-3.8-flash", "gemini-3-8-flash", "gemini/gemini-3.8-flash"]
)
def test_gemini_3_8_flash_caches_at_its_own_rate(calc, model):
    # Google: context caching $0.075/1M through 2026-12-31 (input $0.75/1M).
    entry = calc.pricing_data["chat"][calc._normalize_model_name(model, "chat")]
    assert entry["cacheReadPrice"] == pytest.approx(0.000075)


# --- GPT-6.2 Astra and Sol (released 2026-11-17) -----------------------------
# developers.openai.com/api/docs/pricing, checked 2026-11-18. Astra is cheaper
# than GPT-6 Astra ($10/$50); Sol keeps GPT-6.1 Sol's rates. A "6.2" name must
# never fall back to a 6 / 6.1 price, and the 6.1 prices must not move.
GPT_6_2_MODELS = [
    ("gpt-6.2-astra", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6-2-astra", 0.008, 0.04, 0.0004, 0.01),
    ("openai/gpt-6.2-astra", 0.008, 0.04, 0.0004, 0.01),
    ("gpt-6.2-sol", 0.002, 0.01, 0.0001, 0.0025),
    ("gpt-6-2-sol", 0.002, 0.01, 0.0001, 0.0025),
    ("gpt-6-astra", 0.01, 0.05, 0.001, 0.0125),
    ("gpt-6.1-sol", 0.002, 0.01, 0.0001, 0.0025),
]


@pytest.mark.parametrize(
    "model,prompt_price,completion_price,cache_read,cache_write", GPT_6_2_MODELS
)
def test_gpt_6_2_priced(calc, model, prompt_price, completion_price, cache_read, cache_write):
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 1000,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 1000,
    }
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["cache_read"] == pytest.approx(cache_read)
    assert costs["cache_write"] == pytest.approx(cache_write)
    plain = calc.calculate_granular_cost(
        model, {"prompt_tokens": 1000, "completion_tokens": 0}, "chat"
    )
    assert plain["prompt"] == pytest.approx(prompt_price)


# --- November 2026 sweep -----------------------------------------------------
# models.dev + first-party vendor docs (Google, Thinking Machines, Alibaba,
# Z.AI, Meta, OpenAI) checked 2026-12-03. Four OpenAI "Healthcare" SKUs are
# priced identically to their base model but get their own key so a future
# divergence in HIPAA/BAA pricing doesn't silently inherit the base price.
NOVEMBER_2026_MODELS = [
    ("gemini-4-carbon", 0.004, 0.02),
    ("gemini/gemini-4-carbon", 0.004, 0.02),
    ("gemini-4-hydrogen", 0.0015, 0.0075),
    ("gemini/gemini-4-hydrogen", 0.0015, 0.0075),
    ("gemini-4-neon", 0.003, 0.015),
    ("gemini/gemini-4-neon", 0.003, 0.015),
    ("inkling-2-small", 0.0003, 0.001),
    ("thinkingmachines/Inkling-2-Small", 0.0003, 0.001),
    ("inkling-2-mini", 0.00015, 0.0005),
    ("thinkingmachines/Inkling-2-Mini", 0.00015, 0.0005),
    ("qwen4-max", 0.0015, 0.0045),
    ("Qwen/Qwen4-Max", 0.0015, 0.0045),
    ("glm-5.4", 0.0014, 0.0044),
    ("glm-5-4", 0.0014, 0.0044),
    ("zai/glm-5.4", 0.0014, 0.0044),
    ("glm-5.3-flashx-legal", 0.00037, 0.00125),
    ("glm-5-3-flashx-legal", 0.00037, 0.00125),
    ("zai/glm-5.3-flashx-legal", 0.00037, 0.00125),
    ("muse-ember-1.0", 0.0001, 0.0005),
    ("muse-ember-1-0", 0.0001, 0.0005),
    ("muse-ember", 0.0001, 0.0005),
    ("hy4-flash", 7e-05, 0.000281),
    ("tencent/hy4-flash", 7e-05, 0.000281),
    ("daisyrose-27b", 0.00015, 0.001875),
    ("RadixArk/DaisyRose-27B", 0.00015, 0.001875),
    ("lingsante-3.1-air-vl", 6e-05, 0.00018),
    ("inclusionAI/LingSante-3.1-air-VL", 6e-05, 0.00018),
    ("ripple-65b-preview", 0.0002, 0.0006),
    ("ricursive-ai/ripple-65b-preview", 0.0002, 0.0006),
    ("gpt-6-astra-healthcare", 0.01, 0.05),
    ("gpt-6.1-sol-healthcare", 0.002, 0.01),
    ("gpt-6-1-sol-healthcare", 0.002, 0.01),
    ("gpt-6.2-astra-healthcare", 0.008, 0.04),
    ("gpt-6-2-astra-healthcare", 0.008, 0.04),
    ("gpt-6.2-sol-healthcare", 0.002, 0.01),
    ("gpt-6-2-sol-healthcare", 0.002, 0.01),
]


@pytest.mark.parametrize("model,prompt_price,completion_price", NOVEMBER_2026_MODELS)
def test_november_2026_model_cost(calc, model, prompt_price, completion_price):
    usage = {"prompt_tokens": 1000, "completion_tokens": 1000}
    costs = calc.calculate_granular_cost(model, usage, "chat")
    assert costs["prompt"] == pytest.approx(prompt_price)
    assert costs["completion"] == pytest.approx(completion_price)
    assert costs["total"] == pytest.approx(prompt_price + completion_price)


# Dated-snapshot routing for each new family: a novel suffix must land on the
# new key, not collapse onto a shorter, unrelated sibling.
NOVEMBER_2026_SNAPSHOT_ROUTING = [
    ("gemini-4-carbon-20261210", "gemini-4-carbon"),
    ("gemini-4-neon@eu", "gemini-4-neon"),
    ("qwen4-max-2026-11-16", "qwen4-max"),
    (
        "thinkingmachines/Inkling-2-Small:peft:262144",
        "thinkingmachines/Inkling-2-Small:peft:262144",
    ),
    ("thinkingmachines/Inkling-2-Mini:peft:262144", "thinkingmachines/Inkling-2-Mini:peft:262144"),
    # Hy4-flash must resolve to its own key, not fall back to the cheaper
    # non-flash "hy4" (a real bug before this sweep: every Hy4-flash caller
    # was billed at the Hy4 rate because no "hy4-flash" key existed).
    ("accounts/fireworks/models/hy4-flash", "hy4-flash"),
    ("tencent/Hy4-flash", "tencent/hy4-flash"),
    # GLM-5.3-FlashX-Legal's dashed form must resolve to the Legal variant,
    # not fall through to the base GLM-5.3 price (a real ~4x overbilling bug
    # before this sweep: "glm-5-3-flashx-legal" had no dashed key, so it
    # collapsed onto "glm-5-3" at $1.4/$4.4 instead of $0.37/$1.25).
    ("glm-5-3-flashx-legal-20261124", "glm-5-3-flashx-legal"),
    ("zai/glm-5-3-flashx-legal", "zai/glm-5-3-flashx-legal"),
    ("gpt-6.2-astra-healthcare-2026-11-24", "gpt-6.2-astra-healthcare"),
]


@pytest.mark.parametrize("requested,expected_key", NOVEMBER_2026_SNAPSHOT_ROUTING)
def test_november_2026_snapshot_alias_routing(calc, requested, expected_key):
    assert calc._normalize_model_name(requested, "chat") == expected_key


def test_glm_5_3_flashx_legal_dashed_alias_does_not_fall_back_to_base_glm_5_3(calc):
    """The specific regression above, stated as its own case."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 0}
    legal = calc.calculate_granular_cost("glm-5-3-flashx-legal", usage, "chat")
    base = calc.calculate_granular_cost("glm-5-3", usage, "chat")
    assert legal["prompt"] < base["prompt"]
    assert legal["prompt"] == pytest.approx(0.00037)


def test_hy4_flash_does_not_fall_back_to_hy4(calc):
    """The specific regression above, stated as its own case."""
    usage = {"prompt_tokens": 1000, "completion_tokens": 0}
    flash = calc.calculate_granular_cost("hy4-flash", usage, "chat")
    base = calc.calculate_granular_cost("hy4", usage, "chat")
    assert flash["prompt"] < base["prompt"]
    assert flash["prompt"] == pytest.approx(7e-05)
