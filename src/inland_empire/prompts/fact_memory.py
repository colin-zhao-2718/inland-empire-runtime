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
        "Use memory_class = slot for short profile facts, memory_class = entry for "
        "durable explicit memories, and memory_class = current_state only for useful "
        "short-lived emotional state, active concern, or conversational boundary."
    ),
    rules=[
        "Default to explicit extraction. Only include inference when the mode is normal_summarize and the inferred memory is an entry backed by strong repeated evidence.",
        "In normal_summarize mode, you may include high_confidence_multi_turn_inference "
        "for entry memories only when it is strongly supported across multiple turns.",
        "In idle_flush mode, return explicit_user_statement only.",
        "Only use these slot keys: nickname, occupation, location.",
        "For entry memories, only use these topics: preference, life_context, interaction_preference.",
        "For current_state, only use emotional_state, active_concern, or boundary; set durability=transient and choose a bounded scope.",
        "Classify subject_type as user, third_party, quoted_content, or unknown. Never attribute quoted, pasted, fictional, or third-party content to the user.",
        "Set generalization_risk=high when a one-time emotion or situation is being generalized into a stable trait.",
        "Use candidate_kind=correction when the user explicitly corrects a stored fact or preference, and candidate_kind=boundary for an explicit interaction boundary.",
        "Diagnosis-like psychological interpretation must use sensitivity=diagnosis_like and must not be presented as an explicit fact.",
        "Do not infer slot memories.",
        "Do not extract relationship_status in this phase.",
        "Do not store temporary mood as durable memory; it may only be current_state when useful for the near-term conversation.",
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
