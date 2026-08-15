from pathlib import Path

import chromadb

from inland_empire.persistence import runtime_store as database
from scripts.audit_runtime_truth import (
    _group_legacy_dependencies,
    _scan_legacy_thought_trigger_dependencies,
    audit_runtime_truth,
)
from tests.path_helpers import build_project_audit_paths


def _write_fake_runtime_dependencies(project_root: Path) -> None:
    package_root = project_root / "src" / "inland_empire"
    (package_root / "core" / "nodes").mkdir(parents=True, exist_ok=True)
    (package_root / "memory").mkdir(parents=True, exist_ok=True)
    (package_root / "managers").mkdir(parents=True, exist_ok=True)

    (package_root / "core" / "nodes" / "thought_activation.py").write_text(
        """
def thought_activation_node(memory_store, message, user_id):
    legacy_result = memory_store.query_thought_triggers(message, user_id)
    return legacy_result
""".strip(),
        encoding="utf-8",
    )
    (package_root / "memory" / "vector_store.py").write_text(
        """
class ChromaMemoryStore:
    def __init__(self):
        self.thought_triggers = self.client.get_collection(name="thought_triggers")

    def query_thought_triggers(self, message, user_id):
        return self.thought_triggers.query(query_texts=[message])

    def add_dynamic_thought(self, thought_obj):
        self.thought_triggers.add(ids=[thought_obj.id], documents=[thought_obj.problem])
""".strip(),
        encoding="utf-8",
    )
    (package_root / "managers" / "session_manager.py").write_text(
        """
def _ensure_thought_narrative_consistency(client):
    collection = client.get_collection(name="thought_triggers")
    return collection
""".strip(),
        encoding="utf-8",
    )


def test_audit_runtime_truth_reports_summary_and_anomalies(tmp_path, monkeypatch):
    project_root = build_project_audit_paths(tmp_path / "project").base_dir
    project_root.mkdir(parents=True, exist_ok=True)
    _write_fake_runtime_dependencies(project_root)

    project_paths = build_project_audit_paths(project_root)
    db_path = project_paths.runtime_db
    chroma_path = project_paths.chroma_dir

    monkeypatch.setattr("inland_empire.persistence.sqlite.connection.DB_PATH", str(db_path))
    database.init_db()

    game_definition_id = "thought_game_rain"
    user_id = database.create_user("audit_user", "hash")
    database.upsert_thought_definition(
        thought_definition_id=game_definition_id,
        source_type="game_seeded",
        creator_user_id=None,
        name="雨中的怀疑",
        english_name="Rain Suspicion",
        problem="原作里的雨和怀疑。",
        resolution="把怀疑变成观察。",
        trigger_semantics=["雨", "怀疑"],
        semantic_text_version="v1",
    )
    user_generated_definition_id = "tdf_existing"
    database.upsert_thought_definition(
        thought_definition_id=user_generated_definition_id,
        source_type="user_generated",
        creator_user_id=user_id,
        name="已存在的用户思维",
        problem="保留我的版本。",
        resolution="保留。",
        trigger_semantics=["自己"],
        semantic_text_version="v_debug",
    )

    uth_game_1 = database.create_user_thought(
        user_id=user_id,
        thought_definition_id=game_definition_id,
        state="internalized",
        progress=3,
    )
    database.create_user_thought(
        user_id=user_id,
        thought_definition_id=game_definition_id,
        state="internalized",
        progress=4,
    )
    uth_discovered = database.create_user_thought(
        user_id=user_id,
        thought_definition_id=user_generated_definition_id,
        state="discovered",
        progress=1,
    )
    database.upsert_user_skill_stats(
        user_id=user_id,
        skill_name="Empathy",
        activated_count=2,
        resonated_count=1,
        last_activated_at="2026-03-01T00:00:00+00:00",
        last_resonated_at="2026-03-02T00:00:00+00:00",
    )

    conn = database.get_db()
    cursor = conn.cursor()
    cursor.execute(
        """
        UPDATE user_thoughts
        SET is_activatable = 1
        WHERE user_thought_id = ?
        """,
        (uth_discovered,),
    )
    cursor.execute(
        """
        INSERT INTO user_thoughts (
            user_thought_id,
            user_id,
            thought_definition_id,
            state,
            progress,
            is_activatable
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        ("uth_orphaned", user_id, "tdf_missing", "internalized", 0, 1),
    )

    conn.commit()
    conn.close()

    client = chromadb.PersistentClient(path=str(chroma_path))
    reference = client.get_or_create_collection("thought_reference_corpus")
    reference.add(
        ids=["thought_game_rain"],
        documents=["雨中的怀疑\n原作里的雨和怀疑。"],
        metadatas=[{"thought_definition_id": game_definition_id}],
    )
    legacy = client.get_or_create_collection("thought_triggers")
    legacy.add(
        ids=["legacy_1"],
        documents=["legacy thought trigger"],
        metadatas=[{"source_type": "game_seeded"}],
    )
    user_triggers = client.get_or_create_collection("user_thought_triggers")
    user_triggers.add(
        ids=[uth_game_1, uth_discovered, "uth_missing_in_sqlite"],
        documents=["valid", "invalid", "orphaned"],
        metadatas=[
            {
                "user_id": user_id,
                "user_thought_id": uth_game_1,
                "semantic_text_version": "v1",
            },
            {
                "user_id": "wrong_user",
                "user_thought_id": uth_discovered,
            },
            {
                "user_id": user_id,
                "user_thought_id": "uth_missing_in_sqlite",
                "semantic_text_version": "v1",
            },
        ],
    )

    report = audit_runtime_truth(
        db_path=db_path,
        chroma_path=chroma_path,
        project_root=project_root,
    )

    assert report["sqlite"] == {
        "thought_definitions_total": 2,
        "game_seeded_total": 1,
        "user_generated_total": 1,
        "user_thoughts_total": 4,
        "user_thoughts_by_state": {
            "discovered": 1,
            "internalized": 3,
        },
        "user_skills_total": 1,
    }
    assert report["chroma"] == {
        "collections": [
            "thought_reference_corpus",
            "thought_triggers",
            "user_thought_triggers",
        ],
        "thought_reference_corpus_count": 1,
        "thought_triggers_count": 1,
        "user_thought_triggers_count": 3,
    }
    assert report["anomalies"] == {
        "orphaned_user_thoughts": 1,
        "state_is_activatable_mismatches": 1,
        "non_activatable_user_thought_triggers": 1,
        "orphaned_user_thought_trigger_entries": 1,
        "user_thought_trigger_user_mismatches": 1,
        "blank_definition_semantic_text_versions": 0,
        "blank_reference_corpus_semantic_text_versions": 1,
        "blank_user_trigger_semantic_text_versions": 1,
        "definition_semantic_text_versions": ["v1", "v_debug"],
    }

    grouped = report["legacy_thought_triggers_dependencies"]
    assert set(grouped.keys()) == {"dual_read", "session_consistency", "other"}
    assert any(
        entry["function"] == "_ensure_thought_narrative_consistency"
        for entry in grouped["session_consistency"]
    )
    assert any(
        entry["function"] == "thought_activation_node"
        for entry in grouped["dual_read"]
    )
    assert any(
        entry["path"] == "src/inland_empire/memory/vector_store.py"
        for entry in grouped["other"]
    )

    assert report["summary"] == {
        "runtime_truth_status": {
            "thought_definitions_total": 2,
            "user_thoughts_total": 4,
            "user_skills_total": 1,
            "thought_reference_corpus_count": 1,
            "user_thought_triggers_count": 3,
        },
        "critical_compatibility_dependencies": [
            {
                "category": "dual_read",
                "paths": ["src/inland_empire/core/nodes/thought_activation.py"],
            },
            {
                "category": "session_consistency",
                "paths": ["src/inland_empire/managers/session_manager.py"],
            },
        ],
        "cleanup_candidates": [
            "src/inland_empire/memory/vector_store.py",
        ],
        "anomaly_totals": {
            "orphaned_user_thoughts": 1,
            "state_is_activatable_mismatches": 1,
            "non_activatable_user_thought_triggers": 1,
            "orphaned_user_thought_trigger_entries": 1,
            "user_thought_trigger_user_mismatches": 1,
            "blank_definition_semantic_text_versions": 0,
            "blank_reference_corpus_semantic_text_versions": 1,
            "blank_user_trigger_semantic_text_versions": 1,
        },
    }


def test_audit_runtime_truth_treats_debug_only_legacy_dual_read_as_cleanup_candidate(
    tmp_path,
):
    project_root = build_project_audit_paths(tmp_path / "project").base_dir
    package_root = project_root / "src" / "inland_empire"
    (package_root / "core" / "nodes").mkdir(parents=True, exist_ok=True)
    (package_root / "memory").mkdir(parents=True, exist_ok=True)

    (package_root / "core" / "nodes" / "thought_activation.py").write_text(
        """
def _maybe_log_debug_legacy_dual_read(memory_store, message, user_id):
    legacy_result = memory_store.query_thought_triggers(message, user_id)
    return legacy_result
""".strip(),
        encoding="utf-8",
    )
    (package_root / "memory" / "vector_store.py").write_text(
        """
class ChromaMemoryStore:
    def query_thought_triggers(self, message, user_id):
        return None
""".strip(),
        encoding="utf-8",
    )

    grouped = _group_legacy_dependencies(
        _scan_legacy_thought_trigger_dependencies(project_root)
    )

    assert grouped["dual_read"] == []
    assert any(
        entry["function"] == "_maybe_log_debug_legacy_dual_read"
        for entry in grouped["other"]
    )
