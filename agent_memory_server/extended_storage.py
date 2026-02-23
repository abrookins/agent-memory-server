"""Extended storage backends for structured memory types.

Provides storage for Thread, Document, Skill, Artifact, and Reflection types
using markdown files with YAML frontmatter (or pure YAML for threads).
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

import yaml

from agent_memory_server.extended_memory_models import (
    Artifact,
    Document,
    Reflection,
    Skill,
    Thread,
)
from agent_memory_server.storage_backend import (
    format_frontmatter,
    parse_frontmatter,
    sanitize_filename,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Body fields for each model type (content stored in markdown body, not frontmatter)
BODY_FIELDS: dict[str, set[str]] = {
    "Thread": set(),  # Threads are pure YAML, no markdown body
    "Document": {"content"},
    "Skill": {"instructions"},
    "Artifact": {"content"},
    "Reflection": {"text"},
}

# Fields that are derived and shouldn't be stored in frontmatter
DERIVED_FIELDS: dict[str, set[str]] = {
    "Document": {"chunks"},  # Regenerated from content on load
    "Thread": {"chunks"},  # Regenerated from messages on load
}


class ExtendedMarkdownStorage:
    """Storage backend for extended memory types.

    File structure:
        base_path/
            threads/
                {thread_id}.yaml
            documents/
                {document_id}.md
            skills/
                {name}.md
            artifacts/
                {name}.md
            reflections/
                {reflection_id}.md
    """

    def __init__(
        self,
        base_path: str | Path,
        threads_dir: str = "threads",
        documents_dir: str = "documents",
        skills_dir: str = "skills",
        artifacts_dir: str = "artifacts",
        reflections_dir: str = "reflections",
    ):
        """Initialize the extended storage backend."""
        self.base_path = Path(base_path)
        self.threads_path = self.base_path / threads_dir
        self.documents_path = self.base_path / documents_dir
        self.skills_path = self.base_path / skills_dir
        self.artifacts_path = self.base_path / artifacts_dir
        self.reflections_path = self.base_path / reflections_dir

        # Create directories
        for path in [
            self.threads_path,
            self.documents_path,
            self.skills_path,
            self.artifacts_path,
            self.reflections_path,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    # Thread Operations (Pure YAML)
    # --------------------------------------------------------------------------

    async def save_thread(self, thread: Thread) -> str:
        """Save a thread, auto-generating message chunks."""
        thread.generate_chunks()
        thread.updated_at = datetime.now(UTC)

        data = thread.model_dump(mode="json")
        # Remove derived fields
        data.pop("chunks", None)

        file_path = self.threads_path / f"{thread.thread_id}.yaml"
        content = yaml.dump(data, default_flow_style=False, allow_unicode=True)
        file_path.write_text(content, encoding="utf-8")

        logger.debug(f"Saved thread {thread.thread_id} to {file_path}")
        return thread.thread_id

    async def load_thread(self, thread_id: str) -> Thread | None:
        """Load a thread by ID, regenerating chunks."""
        file_path = self.threads_path / f"{thread_id}.yaml"
        if not file_path.exists():
            return None

        content = file_path.read_text(encoding="utf-8")
        data = yaml.safe_load(content)
        thread = Thread.model_validate(data)
        thread.generate_chunks()
        return thread

    async def list_threads(
        self, project_id: str | None = None, namespace: str | None = None
    ) -> list[Thread]:
        """List all threads, optionally filtered."""
        threads = []
        for file_path in self.threads_path.glob("*.yaml"):
            content = file_path.read_text(encoding="utf-8")
            data = yaml.safe_load(content)
            thread = Thread.model_validate(data)
            thread.generate_chunks()

            if project_id and thread.project_id != project_id:
                continue
            if namespace and thread.namespace != namespace:
                continue

            threads.append(thread)
        return threads

    async def delete_thread(self, thread_id: str) -> bool:
        """Delete a thread by ID."""
        file_path = self.threads_path / f"{thread_id}.yaml"
        if file_path.exists():
            file_path.unlink()
            logger.debug(f"Deleted thread {thread_id}")
            return True
        return False

    # --------------------------------------------------------------------------
    # Document Operations (Markdown with frontmatter)
    # --------------------------------------------------------------------------

    async def save_document(self, document: Document) -> str:
        """Save a document, auto-generating chunks."""
        document.generate_chunks()
        document.updated_at = datetime.now(UTC)

        frontmatter, body = self._model_to_frontmatter(document, "Document")
        file_path = self.documents_path / f"{document.document_id}.md"
        content = format_frontmatter(frontmatter, body)
        file_path.write_text(content, encoding="utf-8")

        logger.debug(f"Saved document {document.document_id} to {file_path}")
        return document.document_id

    async def load_document(self, document_id: str) -> Document | None:
        """Load a document by ID, regenerating chunks."""
        file_path = self.documents_path / f"{document_id}.md"
        if not file_path.exists():
            return None

        doc = self._load_markdown_file(file_path, Document, "content")
        if doc:
            doc.generate_chunks()
        return doc

    async def list_documents(
        self,
        project_id: str | None = None,
        namespace: str | None = None,
        source_type: str | None = None,
    ) -> list[Document]:
        """List all documents, optionally filtered."""
        documents = []
        for file_path in self.documents_path.glob("*.md"):
            doc = self._load_markdown_file(file_path, Document, "content")
            if doc:
                doc.generate_chunks()

                if project_id and doc.project_id != project_id:
                    continue
                if namespace and doc.namespace != namespace:
                    continue
                if source_type and doc.source_type != source_type:
                    continue

                documents.append(doc)
        return documents

    async def delete_document(self, document_id: str) -> bool:
        """Delete a document by ID."""
        file_path = self.documents_path / f"{document_id}.md"
        if file_path.exists():
            file_path.unlink()
            logger.debug(f"Deleted document {document_id}")
            return True
        return False

    # --------------------------------------------------------------------------
    # Skill Operations (Markdown with frontmatter)
    # --------------------------------------------------------------------------

    async def save_skill(self, skill: Skill) -> str:
        """Save a skill."""
        skill.updated_at = datetime.now(UTC)

        frontmatter, body = self._model_to_frontmatter(skill, "Skill")
        safe_name = sanitize_filename(skill.name)
        file_path = self.skills_path / f"{safe_name}.md"
        content = format_frontmatter(frontmatter, body)
        file_path.write_text(content, encoding="utf-8")

        logger.debug(f"Saved skill {skill.skill_id} to {file_path}")
        return skill.skill_id

    async def load_skill(self, skill_id: str) -> Skill | None:
        """Load a skill by ID."""
        for file_path in self.skills_path.glob("*.md"):
            skill = self._load_markdown_file(file_path, Skill, "instructions")
            if skill and skill.skill_id == skill_id:
                return skill
        return None

    async def load_skill_by_name(self, name: str) -> Skill | None:
        """Load a skill by name."""
        safe_name = sanitize_filename(name)
        file_path = self.skills_path / f"{safe_name}.md"
        if not file_path.exists():
            return None
        return self._load_markdown_file(file_path, Skill, "instructions")

    async def list_skills(
        self, project_id: str | None = None, namespace: str | None = None
    ) -> list[Skill]:
        """List all skills, optionally filtered."""
        skills = []
        for file_path in self.skills_path.glob("*.md"):
            skill = self._load_markdown_file(file_path, Skill, "instructions")
            if skill:
                if project_id and skill.project_id != project_id:
                    continue
                if namespace and skill.namespace != namespace:
                    continue
                skills.append(skill)
        return skills

    async def delete_skill(self, skill_id: str) -> bool:
        """Delete a skill by ID."""
        for file_path in self.skills_path.glob("*.md"):
            skill = self._load_markdown_file(file_path, Skill, "instructions")
            if skill and skill.skill_id == skill_id:
                file_path.unlink()
                logger.debug(f"Deleted skill {skill_id}")
                return True
        return False

    # --------------------------------------------------------------------------
    # Artifact Operations (Markdown with frontmatter)
    # --------------------------------------------------------------------------

    async def save_artifact(self, artifact: Artifact) -> str:
        """Save an artifact."""
        artifact.updated_at = datetime.now(UTC)

        frontmatter, body = self._model_to_frontmatter(artifact, "Artifact")
        safe_name = sanitize_filename(artifact.name)
        file_path = self.artifacts_path / f"{safe_name}.md"
        content = format_frontmatter(frontmatter, body)
        file_path.write_text(content, encoding="utf-8")

        logger.debug(f"Saved artifact {artifact.artifact_id} to {file_path}")
        return artifact.artifact_id

    async def load_artifact(self, artifact_id: str) -> Artifact | None:
        """Load an artifact by ID."""
        for file_path in self.artifacts_path.glob("*.md"):
            artifact = self._load_markdown_file(file_path, Artifact, "content")
            if artifact and artifact.artifact_id == artifact_id:
                return artifact
        return None

    async def load_artifact_by_name(self, name: str) -> Artifact | None:
        """Load an artifact by name."""
        safe_name = sanitize_filename(name)
        file_path = self.artifacts_path / f"{safe_name}.md"
        if not file_path.exists():
            return None
        return self._load_markdown_file(file_path, Artifact, "content")

    async def list_artifacts(
        self, project_id: str | None = None, namespace: str | None = None
    ) -> list[Artifact]:
        """List all artifacts, optionally filtered."""
        artifacts = []
        for file_path in self.artifacts_path.glob("*.md"):
            artifact = self._load_markdown_file(file_path, Artifact, "content")
            if artifact:
                if project_id and artifact.project_id != project_id:
                    continue
                if namespace and artifact.namespace != namespace:
                    continue
                artifacts.append(artifact)
        return artifacts

    async def delete_artifact(self, artifact_id: str) -> bool:
        """Delete an artifact by ID."""
        for file_path in self.artifacts_path.glob("*.md"):
            artifact = self._load_markdown_file(file_path, Artifact, "content")
            if artifact and artifact.artifact_id == artifact_id:
                file_path.unlink()
                logger.debug(f"Deleted artifact {artifact_id}")
                return True
        return False

    # --------------------------------------------------------------------------
    # Reflection Operations (Markdown with frontmatter)
    # --------------------------------------------------------------------------

    async def save_reflection(self, reflection: Reflection) -> str:
        """Save a reflection."""
        reflection.updated_at = datetime.now(UTC)

        frontmatter, body = self._model_to_frontmatter(reflection, "Reflection")
        file_path = self.reflections_path / f"{reflection.reflection_id}.md"
        content = format_frontmatter(frontmatter, body)
        file_path.write_text(content, encoding="utf-8")

        logger.debug(f"Saved reflection {reflection.reflection_id} to {file_path}")
        return reflection.reflection_id

    async def load_reflection(self, reflection_id: str) -> Reflection | None:
        """Load a reflection by ID."""
        file_path = self.reflections_path / f"{reflection_id}.md"
        if not file_path.exists():
            return None
        return self._load_markdown_file(file_path, Reflection, "text")

    async def list_reflections(
        self,
        project_id: str | None = None,
        namespace: str | None = None,
        skill_id: str | None = None,
    ) -> list[Reflection]:
        """List all reflections, optionally filtered."""
        reflections = []
        for file_path in self.reflections_path.glob("*.md"):
            reflection = self._load_markdown_file(file_path, Reflection, "text")
            if reflection:
                if project_id and reflection.project_id != project_id:
                    continue
                if namespace and reflection.namespace != namespace:
                    continue
                if skill_id and reflection.skill_id != skill_id:
                    continue
                reflections.append(reflection)
        return reflections

    async def delete_reflection(self, reflection_id: str) -> bool:
        """Delete a reflection by ID."""
        file_path = self.reflections_path / f"{reflection_id}.md"
        if file_path.exists():
            file_path.unlink()
            logger.debug(f"Deleted reflection {reflection_id}")
            return True
        return False

    # --------------------------------------------------------------------------
    # Helper Methods
    # --------------------------------------------------------------------------

    def _model_to_frontmatter(
        self, model: T, model_type: str
    ) -> tuple[dict, str]:
        """Convert a model to frontmatter dict and body text."""
        data = model.model_dump(mode="json")
        body_field_names = BODY_FIELDS.get(model_type, set())
        derived_field_names = DERIVED_FIELDS.get(model_type, set())

        frontmatter = {}
        body_parts = []

        for key, value in data.items():
            if key in body_field_names:
                if value:
                    body_parts.append(str(value))
            elif key in derived_field_names:
                pass  # Skip derived fields
            elif value is not None:
                frontmatter[key] = value

        body = "\n\n".join(body_parts)
        return frontmatter, body

    def _load_markdown_file(
        self, file_path: Path, model_class: type[T], body_field: str
    ) -> T | None:
        """Load a markdown file with frontmatter into a model."""
        if not file_path.exists():  # pragma: no cover
            return None

        content = file_path.read_text(encoding="utf-8")
        frontmatter, body = parse_frontmatter(content)
        frontmatter[body_field] = body

        # Derive name from filename if missing (for Skill, Artifact)
        if "name" not in frontmatter or not frontmatter["name"]:
            frontmatter["name"] = file_path.stem

        # Parse datetime fields
        for dt_field in [
            "created_at",
            "updated_at",
            "last_accessed",
            "last_summarized_at",
        ]:
            if dt_field in frontmatter and frontmatter[dt_field]:
                val = frontmatter[dt_field]
                if isinstance(val, str):
                    frontmatter[dt_field] = datetime.fromisoformat(val)

        return model_class.model_validate(frontmatter)

    def scan_all_files(self) -> dict[str, list[Path]]:
        """Scan and return all memory file paths by type.

        Returns:
            Dict mapping memory type to list of file paths
        """
        return {
            "thread": list(self.threads_path.glob("*.yaml")),
            "document": list(self.documents_path.glob("*.md")),
            "skill": list(self.skills_path.glob("*.md")),
            "artifact": list(self.artifacts_path.glob("*.md")),
            "reflection": list(self.reflections_path.glob("*.md")),
        }

