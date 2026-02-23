"""Extended memory models for structured content types.

These models support richer memory types beyond simple text snippets:
- Thread: Conversation threads with messages and chunking
- Document: Long documents with chunking for RAG
- Skill: Reusable procedures/instructions
- Artifact: Collaborative work products
- Reflection: Agent learnings and insights

Based on the easy-mcp-memory project models.
"""

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field
from ulid import ULID


def generate_id(prefix: str) -> str:
    """Generate a unique ID with the given prefix using ULID."""
    return f"{prefix}_{ULID()}"


class ThreadMessage(BaseModel):
    """A single message in a thread."""

    role: Literal["user", "assistant", "system"]
    text: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MessageChunk(BaseModel):
    """A chunk of thread messages for RAG retrieval.

    Unlike document chunks which split by character count, message chunks
    group consecutive messages together for semantic search.
    """

    chunk_index: int  # 0-based index within the thread
    text: str  # Combined message content
    message_start: int  # Starting message index (inclusive)
    message_end: int  # Ending message index (exclusive)


class Thread(BaseModel):
    """A conversation thread containing messages.

    Stored as YAML file. Messages are chunked for semantic search.
    """

    thread_id: str = Field(default_factory=lambda: generate_id("t"))
    title: str | None = None
    project_id: str | None = None
    namespace: str | None = None
    user_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed: datetime | None = None
    access_count: int = 0
    messages: list[ThreadMessage] = Field(default_factory=list)
    summary: str | None = None
    last_summarized_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)

    # Chunking configuration
    chunk_size: int = 5  # Target messages per chunk
    chunks: list[MessageChunk] = Field(default_factory=list)

    def generate_chunks(self) -> None:
        """Generate chunks from messages using configured chunk_size."""
        if not self.messages:
            self.chunks = []
            return

        chunks: list[MessageChunk] = []
        for i in range(0, len(self.messages), self.chunk_size):
            end_idx = min(i + self.chunk_size, len(self.messages))
            chunk_messages = self.messages[i:end_idx]

            text_parts = []
            for msg in chunk_messages:
                role = msg.role.upper()
                text_parts.append(f"[{role}]: {msg.text}")

            chunks.append(
                MessageChunk(
                    chunk_index=len(chunks),
                    text="\n\n".join(text_parts),
                    message_start=i,
                    message_end=end_idx,
                )
            )

        self.chunks = chunks


class DocumentChunk(BaseModel):
    """A chunk of a document for RAG retrieval."""

    chunk_index: int
    text: str
    start_char: int
    end_char: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None


class Document(BaseModel):
    """A document stored for RAG retrieval.

    Documents are chunked automatically for efficient semantic search.
    Stored as markdown with YAML frontmatter.
    """

    document_id: str = Field(default_factory=lambda: generate_id("d"))
    name: str
    source: str | None = None
    source_type: str | None = None  # e.g., "book", "article", "transcript"
    source_metadata: dict[str, str] = Field(default_factory=dict)
    parent_document_id: str | None = None
    project_id: str | None = None
    namespace: str | None = None
    user_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed: datetime | None = None
    access_count: int = 0
    tags: list[str] = Field(default_factory=list)

    # Chunking configuration
    chunk_size: int = 1000  # Target characters per chunk
    chunk_overlap: int = 200

    # Content and chunks
    content: str = ""
    chunks: list[DocumentChunk] = Field(default_factory=list)

    def generate_chunks(self) -> None:
        """Generate chunks from content using configured chunk_size and overlap."""
        if not self.content:
            self.chunks = []
            return

        paragraphs = self.content.split("\n\n")
        chunks: list[DocumentChunk] = []
        current_text = ""
        current_start = 0
        char_pos = 0

        for i, para in enumerate(paragraphs):
            para_with_sep = para + ("\n\n" if i < len(paragraphs) - 1 else "")

            combined_len = len(current_text) + len(para_with_sep)
            if combined_len > self.chunk_size and current_text:
                chunks.append(
                    DocumentChunk(
                        chunk_index=len(chunks),
                        text=current_text.strip(),
                        start_char=current_start,
                        end_char=char_pos,
                    )
                )
                overlap_start = max(0, len(current_text) - self.chunk_overlap)
                overlap_text = current_text[overlap_start:]
                current_text = overlap_text + para_with_sep
                current_start = char_pos - len(overlap_text.strip())
            else:
                if not current_text:
                    current_start = char_pos
                current_text += para_with_sep

            char_pos += len(para_with_sep)

        if current_text.strip():
            chunks.append(
                DocumentChunk(
                    chunk_index=len(chunks),
                    text=current_text.strip(),
                    start_char=current_start,
                    end_char=char_pos,
                )
            )

        self.chunks = chunks


class Skill(BaseModel):
    """A reusable skill or procedure.

    Stored as markdown with YAML frontmatter.
    """

    skill_id: str = Field(default_factory=lambda: generate_id("s"))
    name: str
    description: str = ""
    project_id: str | None = None
    namespace: str | None = None
    user_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed: datetime | None = None
    access_count: int = 0
    tags: list[str] = Field(default_factory=list)
    instructions: str = ""  # Markdown body with step-by-step instructions


class Artifact(BaseModel):
    """A collaborative document that the LLM and user work on together.

    Artifacts are persistent documents that can be linked to projects and
    accessed across different conversation threads. They represent work
    products like specifications, designs, code, or any document that
    evolves through collaboration.

    Stored as markdown with YAML frontmatter.
    """

    artifact_id: str = Field(default_factory=lambda: generate_id("a"))
    name: str
    description: str = ""
    content_type: str = "markdown"  # Type: markdown, code, json, yaml, etc.
    path: str | None = None  # Relative path for file-based artifacts
    skill_id: str | None = None  # Optional link to parent Skill
    project_id: str | None = None
    namespace: str | None = None
    user_id: str | None = None
    originating_thread_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed: datetime | None = None
    access_count: int = 0
    tags: list[str] = Field(default_factory=list)
    content: str = ""  # Markdown body with the artifact content


class Reflection(BaseModel):
    """An agent reflection or learning.

    Stored as markdown with YAML frontmatter.
    """

    reflection_id: str = Field(default_factory=lambda: generate_id("r"))
    project_id: str | None = None
    namespace: str | None = None
    user_id: str | None = None
    thread_id: str | None = None
    skill_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_accessed: datetime | None = None
    access_count: int = 0
    tags: list[str] = Field(default_factory=list)
    text: str = ""  # Markdown body with the reflection content

