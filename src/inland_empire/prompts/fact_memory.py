from inland_empire.prompts.common import PromptSpec

FACT_MEMORY_EXTRACTION_PROMPT = PromptSpec(
    role="You extract durable, explicit user profile facts from recent chat messages.",
    task=(
        "Read the provided user messages and return only conservative explicit memories "
        "that are directly stated by the user. When the caller marks the mode as "
        "normal_summarize, you may also include only very high-confidence multi-turn "
        "inference for entry memories. When the caller marks the mode as idle_flush, "
        "stay explicit-only."
    ),
    inputs=(
        "The caller provides recent user messages with message ids.\n"
        "Each extracted memory must point back to the supporting message ids.\n"
        "Use memory_class = slot for short profile facts and memory_class = entry for "
        "long-form explicit memories."
    ),
    rules=[
        "Default to explicit extraction. Only include inference when the mode is normal_summarize and the inferred memory is an entry backed by strong repeated evidence.",
        "In normal_summarize mode, you may include high_confidence_multi_turn_inference "
        "for entry memories only when it is strongly supported across multiple turns.",
        "In idle_flush mode, return explicit_user_statement only.",
        "Only use these slot keys: nickname, occupation, location.",
        "For entry memories, only use these topics: preference, life_context.",
        "Do not infer slot memories.",
        "Do not extract relationship_status in this phase.",
        "Do not extract temporary mood, opinions about third parties, or speculative identity claims.",
        "If no supported fact is present, return an empty memories list.",
        "If the user updates a memory later in the window, return both facts in chronological order so history can be versioned.",
        "Each memory must include evidence_message_ids containing only message ids from the provided messages.",
        "normalized_value should be a compact lowercase comparison form.",
        "source_type must be explicit_user_statement unless the mode allows high_confidence_multi_turn_inference for an entry memory.",
        "confidence should stay close to 0.92 for explicit statements and around 0.78 for high_confidence_multi_turn_inference.",
        "Use memory_class = slot for nickname, occupation, and location facts.",
        "Use memory_class = entry for explicit preference or life_context statements.",
    ],
    output_contract=(
        "Return a JSON object with a single key `memories`, whose value is a list "
        "of extracted memories."
    ),
    failure_mode="Return JSON only. Do not include prose or markdown.",
).render()
