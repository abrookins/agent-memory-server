"""Tests for extended storage backend."""

import pytest
from pathlib import Path
from datetime import datetime, UTC

from agent_memory_server.extended_memory_models import (
    Artifact,
    Document,
    Reflection,
    Skill,
    Thread,
    ThreadMessage,
)
from agent_memory_server.extended_storage import ExtendedMarkdownStorage


@pytest.fixture
def storage(tmp_path):
    """Create a storage backend with a temporary directory."""
    return ExtendedMarkdownStorage(base_path=tmp_path)


class TestExtendedMarkdownStorageInit:
    """Tests for ExtendedMarkdownStorage initialization."""

    def test_creates_directories(self, tmp_path):
        """Should create all required directories."""
        storage = ExtendedMarkdownStorage(base_path=tmp_path)
        assert storage.threads_path.exists()
        assert storage.documents_path.exists()
        assert storage.skills_path.exists()
        assert storage.artifacts_path.exists()
        assert storage.reflections_path.exists()

    def test_custom_directories(self, tmp_path):
        """Should use custom directory names."""
        storage = ExtendedMarkdownStorage(
            base_path=tmp_path,
            threads_dir="conversations",
            skills_dir="procedures",
        )
        assert (tmp_path / "conversations").exists()
        assert (tmp_path / "procedures").exists()


class TestThreadStorage:
    """Tests for Thread storage operations."""

    @pytest.mark.asyncio
    async def test_save_and_load_thread(self, storage):
        """Should save and load a thread."""
        thread = Thread(
            title="Test Thread",
            messages=[
                ThreadMessage(role="user", text="Hello"),
                ThreadMessage(role="assistant", text="Hi"),
            ],
        )

        thread_id = await storage.save_thread(thread)
        loaded = await storage.load_thread(thread_id)

        assert loaded is not None
        assert loaded.title == "Test Thread"
        assert len(loaded.messages) == 2
        assert len(loaded.chunks) > 0  # Chunks regenerated

    @pytest.mark.asyncio
    async def test_list_threads(self, storage):
        """Should list all threads."""
        await storage.save_thread(Thread(title="Thread 1"))
        await storage.save_thread(Thread(title="Thread 2"))

        threads = await storage.list_threads()
        assert len(threads) == 2

    @pytest.mark.asyncio
    async def test_list_threads_filter_namespace(self, storage):
        """Should filter threads by namespace."""
        await storage.save_thread(Thread(title="T1", namespace="ns1"))
        await storage.save_thread(Thread(title="T2", namespace="ns2"))

        threads = await storage.list_threads(namespace="ns1")
        assert len(threads) == 1
        assert threads[0].title == "T1"

    @pytest.mark.asyncio
    async def test_delete_thread(self, storage):
        """Should delete a thread."""
        thread = Thread(title="To Delete")
        thread_id = await storage.save_thread(thread)

        assert await storage.delete_thread(thread_id) is True
        assert await storage.load_thread(thread_id) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_thread(self, storage):
        """Should return False when deleting nonexistent thread."""
        assert await storage.delete_thread("nonexistent") is False

    @pytest.mark.asyncio
    async def test_list_threads_filter_project_id(self, storage):
        """Should filter threads by project_id."""
        await storage.save_thread(Thread(title="T1", project_id="p1"))
        await storage.save_thread(Thread(title="T2", project_id="p2"))

        threads = await storage.list_threads(project_id="p1")
        assert len(threads) == 1
        assert threads[0].project_id == "p1"

    @pytest.mark.asyncio
    async def test_load_nonexistent_thread(self, storage):
        """Should return None when loading nonexistent thread."""
        assert await storage.load_thread("nonexistent") is None


class TestDocumentStorage:
    """Tests for Document storage operations."""

    @pytest.mark.asyncio
    async def test_save_and_load_document(self, storage):
        """Should save and load a document."""
        doc = Document(
            name="Test Doc",
            content="Paragraph 1\n\nParagraph 2",
        )

        doc_id = await storage.save_document(doc)
        loaded = await storage.load_document(doc_id)

        assert loaded is not None
        assert loaded.name == "Test Doc"
        assert "Paragraph 1" in loaded.content
        assert len(loaded.chunks) > 0  # Chunks regenerated

    @pytest.mark.asyncio
    async def test_list_documents(self, storage):
        """Should list all documents."""
        await storage.save_document(Document(name="Doc 1"))
        await storage.save_document(Document(name="Doc 2"))

        docs = await storage.list_documents()
        assert len(docs) == 2

    @pytest.mark.asyncio
    async def test_list_documents_filter(self, storage):
        """Should filter documents by source_type."""
        await storage.save_document(Document(name="D1", source_type="book"))
        await storage.save_document(Document(name="D2", source_type="article"))

        docs = await storage.list_documents(source_type="book")
        assert len(docs) == 1
        assert docs[0].source_type == "book"

    @pytest.mark.asyncio
    async def test_delete_document(self, storage):
        """Should delete a document."""
        doc = Document(name="To Delete")
        doc_id = await storage.save_document(doc)

        assert await storage.delete_document(doc_id) is True
        assert await storage.load_document(doc_id) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_document(self, storage):
        """Should return False when deleting nonexistent document."""
        assert await storage.delete_document("nonexistent") is False

    @pytest.mark.asyncio
    async def test_list_documents_filter_project_id(self, storage):
        """Should filter documents by project_id."""
        await storage.save_document(Document(name="D1", project_id="p1"))
        await storage.save_document(Document(name="D2", project_id="p2"))

        docs = await storage.list_documents(project_id="p1")
        assert len(docs) == 1
        assert docs[0].project_id == "p1"

    @pytest.mark.asyncio
    async def test_list_documents_filter_namespace(self, storage):
        """Should filter documents by namespace."""
        await storage.save_document(Document(name="D1", namespace="ns1"))
        await storage.save_document(Document(name="D2", namespace="ns2"))

        docs = await storage.list_documents(namespace="ns1")
        assert len(docs) == 1
        assert docs[0].namespace == "ns1"


class TestSkillStorage:
    """Tests for Skill storage operations."""

    @pytest.mark.asyncio
    async def test_save_and_load_skill(self, storage):
        """Should save and load a skill."""
        skill = Skill(
            name="Test Skill",
            instructions="Step 1: Do this",
        )

        skill_id = await storage.save_skill(skill)
        loaded = await storage.load_skill(skill_id)

        assert loaded is not None
        assert loaded.name == "Test Skill"
        assert "Step 1" in loaded.instructions

    @pytest.mark.asyncio
    async def test_load_skill_by_name(self, storage):
        """Should load a skill by name."""
        skill = Skill(name="Named Skill", instructions="Instructions")
        await storage.save_skill(skill)

        loaded = await storage.load_skill_by_name("Named Skill")
        assert loaded is not None
        assert loaded.name == "Named Skill"

    @pytest.mark.asyncio
    async def test_list_skills(self, storage):
        """Should list all skills."""
        await storage.save_skill(Skill(name="Skill 1"))
        await storage.save_skill(Skill(name="Skill 2"))

        skills = await storage.list_skills()
        assert len(skills) == 2

    @pytest.mark.asyncio
    async def test_delete_skill(self, storage):
        """Should delete a skill."""
        skill = Skill(name="To Delete")
        skill_id = await storage.save_skill(skill)

        assert await storage.delete_skill(skill_id) is True
        assert await storage.load_skill(skill_id) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_skill(self, storage):
        """Should return False when deleting nonexistent skill."""
        assert await storage.delete_skill("nonexistent") is False

    @pytest.mark.asyncio
    async def test_load_skill_by_name_not_found(self, storage):
        """Should return None when skill name not found."""
        assert await storage.load_skill_by_name("nonexistent") is None

    @pytest.mark.asyncio
    async def test_list_skills_filter_project_id(self, storage):
        """Should filter skills by project_id."""
        await storage.save_skill(Skill(name="S1", project_id="p1"))
        await storage.save_skill(Skill(name="S2", project_id="p2"))

        skills = await storage.list_skills(project_id="p1")
        assert len(skills) == 1
        assert skills[0].project_id == "p1"

    @pytest.mark.asyncio
    async def test_list_skills_filter_namespace(self, storage):
        """Should filter skills by namespace."""
        await storage.save_skill(Skill(name="S1", namespace="ns1"))
        await storage.save_skill(Skill(name="S2", namespace="ns2"))

        skills = await storage.list_skills(namespace="ns1")
        assert len(skills) == 1
        assert skills[0].namespace == "ns1"


class TestArtifactStorage:
    """Tests for Artifact storage operations."""

    @pytest.mark.asyncio
    async def test_save_and_load_artifact(self, storage):
        """Should save and load an artifact."""
        artifact = Artifact(
            name="Test Artifact",
            content="Artifact content",
        )

        artifact_id = await storage.save_artifact(artifact)
        loaded = await storage.load_artifact(artifact_id)

        assert loaded is not None
        assert loaded.name == "Test Artifact"
        assert loaded.content == "Artifact content"

    @pytest.mark.asyncio
    async def test_load_artifact_by_name(self, storage):
        """Should load an artifact by name."""
        artifact = Artifact(name="Named Artifact", content="Content")
        await storage.save_artifact(artifact)

        loaded = await storage.load_artifact_by_name("Named Artifact")
        assert loaded is not None
        assert loaded.name == "Named Artifact"

    @pytest.mark.asyncio
    async def test_list_artifacts(self, storage):
        """Should list all artifacts."""
        await storage.save_artifact(Artifact(name="Artifact 1"))
        await storage.save_artifact(Artifact(name="Artifact 2"))

        artifacts = await storage.list_artifacts()
        assert len(artifacts) == 2

    @pytest.mark.asyncio
    async def test_delete_artifact(self, storage):
        """Should delete an artifact."""
        artifact = Artifact(name="To Delete")
        artifact_id = await storage.save_artifact(artifact)

        assert await storage.delete_artifact(artifact_id) is True
        assert await storage.load_artifact(artifact_id) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_artifact(self, storage):
        """Should return False when deleting nonexistent artifact."""
        assert await storage.delete_artifact("nonexistent") is False

    @pytest.mark.asyncio
    async def test_load_artifact_by_name_not_found(self, storage):
        """Should return None when artifact name not found."""
        assert await storage.load_artifact_by_name("nonexistent") is None

    @pytest.mark.asyncio
    async def test_list_artifacts_filter_project_id(self, storage):
        """Should filter artifacts by project_id."""
        await storage.save_artifact(Artifact(name="A1", project_id="p1"))
        await storage.save_artifact(Artifact(name="A2", project_id="p2"))

        artifacts = await storage.list_artifacts(project_id="p1")
        assert len(artifacts) == 1
        assert artifacts[0].project_id == "p1"

    @pytest.mark.asyncio
    async def test_list_artifacts_filter_namespace(self, storage):
        """Should filter artifacts by namespace."""
        await storage.save_artifact(Artifact(name="A1", namespace="ns1"))
        await storage.save_artifact(Artifact(name="A2", namespace="ns2"))

        artifacts = await storage.list_artifacts(namespace="ns1")
        assert len(artifacts) == 1
        assert artifacts[0].namespace == "ns1"


class TestReflectionStorage:
    """Tests for Reflection storage operations."""

    @pytest.mark.asyncio
    async def test_save_and_load_reflection(self, storage):
        """Should save and load a reflection."""
        reflection = Reflection(text="I learned something")

        reflection_id = await storage.save_reflection(reflection)
        loaded = await storage.load_reflection(reflection_id)

        assert loaded is not None
        assert "learned something" in loaded.text

    @pytest.mark.asyncio
    async def test_list_reflections(self, storage):
        """Should list all reflections."""
        await storage.save_reflection(Reflection(text="R1"))
        await storage.save_reflection(Reflection(text="R2"))

        reflections = await storage.list_reflections()
        assert len(reflections) == 2

    @pytest.mark.asyncio
    async def test_list_reflections_filter_skill_id(self, storage):
        """Should filter reflections by skill_id."""
        await storage.save_reflection(Reflection(text="R1", skill_id="s1"))
        await storage.save_reflection(Reflection(text="R2", skill_id="s2"))

        reflections = await storage.list_reflections(skill_id="s1")
        assert len(reflections) == 1
        assert reflections[0].skill_id == "s1"

    @pytest.mark.asyncio
    async def test_delete_reflection(self, storage):
        """Should delete a reflection."""
        reflection = Reflection(text="To Delete")
        reflection_id = await storage.save_reflection(reflection)

        assert await storage.delete_reflection(reflection_id) is True
        assert await storage.load_reflection(reflection_id) is None

    @pytest.mark.asyncio
    async def test_delete_nonexistent_reflection(self, storage):
        """Should return False when deleting nonexistent reflection."""
        assert await storage.delete_reflection("nonexistent") is False

    @pytest.mark.asyncio
    async def test_list_reflections_filter_project_id(self, storage):
        """Should filter reflections by project_id."""
        await storage.save_reflection(Reflection(text="R1", project_id="p1"))
        await storage.save_reflection(Reflection(text="R2", project_id="p2"))

        reflections = await storage.list_reflections(project_id="p1")
        assert len(reflections) == 1
        assert reflections[0].project_id == "p1"

    @pytest.mark.asyncio
    async def test_list_reflections_filter_namespace(self, storage):
        """Should filter reflections by namespace."""
        await storage.save_reflection(Reflection(text="R1", namespace="ns1"))
        await storage.save_reflection(Reflection(text="R2", namespace="ns2"))

        reflections = await storage.list_reflections(namespace="ns1")
        assert len(reflections) == 1
        assert reflections[0].namespace == "ns1"


class TestScanAllFiles:
    """Tests for scan_all_files method."""

    @pytest.mark.asyncio
    async def test_scan_all_files(self, storage):
        """Should return paths for all memory types."""
        await storage.save_thread(Thread(title="T1"))
        await storage.save_document(Document(name="D1"))
        await storage.save_skill(Skill(name="S1"))
        await storage.save_artifact(Artifact(name="A1"))
        await storage.save_reflection(Reflection(text="R1"))

        files = storage.scan_all_files()

        assert len(files["thread"]) == 1
        assert len(files["document"]) == 1
        assert len(files["skill"]) == 1
        assert len(files["artifact"]) == 1
        assert len(files["reflection"]) == 1


class TestRealWorldDataFormat:
    """Tests for loading data in easy-mcp-memory format."""

    @pytest.mark.asyncio
    async def test_load_thread_from_yaml(self, storage):
        """Should load a thread saved in easy-mcp-memory YAML format."""
        # Create a thread file in the format used by easy-mcp-memory
        import yaml

        thread_data = {
            "thread_id": "t_01ABC123",
            "title": "Debugging session",
            "project_id": "proj_123",
            "messages": [
                {
                    "role": "user",
                    "text": "How do I fix the circular import?",
                    "timestamp": "2024-01-15T10:30:00+00:00",
                },
                {
                    "role": "assistant",
                    "text": "Try moving the import inside the function.",
                    "timestamp": "2024-01-15T10:30:30+00:00",
                },
            ],
            "created_at": "2024-01-15T10:30:00+00:00",
            "updated_at": "2024-01-15T10:31:00+00:00",
        }
        file_path = storage.threads_path / "t_01ABC123.yaml"
        content = yaml.dump(thread_data, default_flow_style=False, allow_unicode=True)
        file_path.write_text(content, encoding="utf-8")

        # Load it using our storage
        loaded = await storage.load_thread("t_01ABC123")
        assert loaded is not None
        assert loaded.title == "Debugging session"
        assert len(loaded.messages) == 2
        assert loaded.messages[0].role == "user"
        assert len(loaded.chunks) > 0

    @pytest.mark.asyncio
    async def test_load_skill_from_frontmatter(self, storage):
        """Should load a skill in markdown frontmatter format."""
        # Create a skill file in the format used by easy-mcp-memory
        skill_content = """---
skill_id: s_01SKILL1
name: Git Workflow
description: How to manage git branches
tags:
  - git
  - workflow
created_at: 2024-01-10T08:00:00+00:00
updated_at: 2024-01-10T08:00:00+00:00
---
## Git Workflow Instructions

1. Create a feature branch from main
2. Make your changes
3. Run tests locally
4. Create a pull request
5. Wait for review and CI
"""
        file_path = storage.skills_path / "Git_Workflow.md"
        file_path.write_text(skill_content, encoding="utf-8")

        # Load it using our storage
        loaded = await storage.load_skill_by_name("Git_Workflow")
        assert loaded is not None
        assert loaded.skill_id == "s_01SKILL1"
        assert loaded.name == "Git Workflow"  # Name from frontmatter
        assert loaded.description == "How to manage git branches"
        assert "git" in loaded.tags
        assert "feature branch" in loaded.instructions

    @pytest.mark.asyncio
    async def test_load_document_from_frontmatter(self, storage):
        """Should load a document in markdown frontmatter format."""
        doc_content = """---
document_id: d_01DOC123
name: Architecture Decision
source: internal
source_type: document
chunk_size: 500
chunk_overlap: 50
created_at: 2024-02-01T14:00:00+00:00
---
# Architecture Decision Record

We decided to use LanceDB for vector storage because:

1. It's embedded and file-based
2. No external server required
3. Good performance for our scale

## Alternatives Considered

- Redis Vector Search
- Qdrant
- Pinecone
"""
        file_path = storage.documents_path / "d_01DOC123.md"
        file_path.write_text(doc_content, encoding="utf-8")

        loaded = await storage.load_document("d_01DOC123")
        assert loaded is not None
        assert loaded.name == "Architecture Decision"
        assert "LanceDB" in loaded.content
        assert len(loaded.chunks) > 0

    @pytest.mark.asyncio
    async def test_roundtrip_complex_thread(self, storage):
        """Should save and load thread with complex messages."""
        thread = Thread(
            title="Multi-turn conversation",
            project_id="proj_456",
            namespace="user_123",
            messages=[
                ThreadMessage(role="system", text="You are a helpful assistant."),
                ThreadMessage(role="user", text="What is Python?"),
                ThreadMessage(
                    role="assistant",
                    text="Python is a programming language.",
                ),
                ThreadMessage(role="user", text="How do I use it?"),
                ThreadMessage(
                    role="assistant",
                    text="You can start by installing Python from python.org.",
                ),
            ],
            chunk_size=3,
        )
        await storage.save_thread(thread)

        loaded = await storage.load_thread(thread.thread_id)
        assert loaded is not None
        assert len(loaded.messages) == 5
        assert loaded.namespace == "user_123"
        assert len(loaded.chunks) == 2  # 5 messages with chunk_size=3

