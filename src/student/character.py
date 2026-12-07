"""The Immutable, canonical public identity for the explorer."""
from src.api import CharacterDefinition


class Character:
    """Character(agent_id); exposes a read-only str agent_id property."""

    def __init__(self, agent_id: str) -> None:
        # Reuse the public definition's validation (nonempty, already trimmed str).
        self._agent_id = CharacterDefinition(agent_id).agent_id

    @property
    def agent_id(self) -> str:
        return self._agent_id
