"""
Genie Space Registry - Configuration system for multiple Genie spaces.

Supports dynamic registration of Genie spaces with their instruction files,
enabling multi-domain reasoning agent routing.
"""

import json
import logging
from typing import Dict, Optional, List
from pathlib import Path
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class GenieSpaceConfig:
    """Configuration for a single Genie space."""

    space_id: str
    name: str
    description: str
    instruction_file: str
    keywords: List[str]
    warehouse_id: Optional[str] = None
    enabled: bool = True

    def load_instructions(self) -> str:
        """Load instruction content from file."""
        if not self.instruction_file:
            return f"# {self.name}\n\nNo instructions available."

        instruction_path = Path(self.instruction_file)

        # Try relative to project root
        if not instruction_path.is_absolute():
            project_root = Path(__file__).parent.parent
            instruction_path = project_root / self.instruction_file

        if instruction_path.is_file():
            content = instruction_path.read_text()
            logger.info(f"Loaded instructions for {self.name}: {len(content)} chars")
            return content
        else:
            logger.warning(f"Instruction file not found: {instruction_path}")
            return f"# {self.name}\n\nNo instructions available."


class SpaceRegistry:
    """Registry for managing multiple Genie spaces."""

    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize space registry.

        Args:
            config_file: Path to JSON config file. If None, uses default location.
        """
        self.spaces: Dict[str, GenieSpaceConfig] = {}
        self.config_file = config_file or self._default_config_path()

        # Load configuration
        self.load_config()

        # If no config exists, create default
        if not self.spaces:
            self._create_default_config()

    def _default_config_path(self) -> Path:
        """Get default config file path."""
        return Path(__file__).parent.parent / "secure" / "spaces_config.json"

    def _create_default_config(self) -> None:
        """Create example configuration template."""
        logger.info("Creating example space configuration template")

        # Example space configuration - users should customize this
        example_space = GenieSpaceConfig(
            space_id="your_space_id_here",
            name="Example Domain",
            description="Description of what this Genie space handles",
            instruction_file="secure/your_instructions.md",
            keywords=["keyword1", "keyword2", "keyword3"],
            enabled=False  # Disabled by default until configured
        )

        self.register_space(example_space)
        self.save_config()

        logger.warning(
            "Created example configuration at %s. "
            "Please edit with your actual Genie space details and set enabled=true",
            self.config_file
        )

    def load_config(self) -> None:
        """Load space configurations from JSON file."""
        config_path = Path(self.config_file)

        if not config_path.exists():
            logger.info(f"Config file not found: {config_path}")
            return

        try:
            with open(config_path, 'r') as f:
                data = json.load(f)

            for space_data in data.get("spaces", []):
                space = GenieSpaceConfig(**space_data)
                self.spaces[space.space_id] = space

            logger.info(f"Loaded {len(self.spaces)} space(s) from config")

        except Exception as e:
            logger.error(f"Failed to load config: {e}")

    def save_config(self) -> None:
        """Save space configurations to JSON file."""
        config_path = Path(self.config_file)

        # Ensure directory exists
        config_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "spaces": [asdict(space) for space in self.spaces.values()]
        }

        try:
            with open(config_path, 'w') as f:
                json.dump(data, f, indent=2)

            logger.info(f"Saved {len(self.spaces)} space(s) to config")

        except Exception as e:
            logger.error(f"Failed to save config: {e}")

    def register_space(self, space: GenieSpaceConfig) -> None:
        """Register a new Genie space."""
        self.spaces[space.space_id] = space
        logger.info(f"Registered space: {space.name} ({space.space_id[:8]}...)")

    def get_space(self, space_id: str) -> Optional[GenieSpaceConfig]:
        """Get space configuration by ID."""
        return self.spaces.get(space_id)

    def get_space_by_name(self, name: str) -> Optional[GenieSpaceConfig]:
        """Get space configuration by name (case-insensitive)."""
        name_lower = name.lower()
        for space in self.spaces.values():
            if space.name.lower() == name_lower:
                return space
        return None

    def list_enabled_spaces(self) -> List[GenieSpaceConfig]:
        """Get all enabled spaces."""
        return [s for s in self.spaces.values() if s.enabled]

    def get_instructions(self, space_id: str) -> Optional[str]:
        """Get instructions for a specific space."""
        space = self.get_space(space_id)
        if space:
            return space.load_instructions()
        return None

    def get_space_for_keywords(self, text: str) -> Optional[GenieSpaceConfig]:
        """
        Find best matching space based on keyword overlap.

        Simple keyword-based matching as fallback if router classifier is unavailable.

        Args:
            text: Query text to match

        Returns:
            Best matching space or None
        """
        text_lower = text.lower()

        matches = []
        for space in self.list_enabled_spaces():
            score = sum(1 for keyword in space.keywords if keyword.lower() in text_lower)
            if score > 0:
                matches.append((score, space))

        if matches:
            # Return space with highest keyword match
            matches.sort(key=lambda x: x[0], reverse=True)
            best_space = matches[0][1]
            logger.info(f"Keyword match: {best_space.name} (score: {matches[0][0]})")
            return best_space

        # Default to first enabled space
        enabled = self.list_enabled_spaces()
        if enabled:
            logger.info(f"No keyword match, using default: {enabled[0].name}")
            return enabled[0]

        return None


# Global registry instance
_registry: Optional[SpaceRegistry] = None


def get_registry(config_file: Optional[str] = None) -> SpaceRegistry:
    """Get or create global space registry instance."""
    global _registry
    if _registry is None:
        _registry = SpaceRegistry(config_file)
    return _registry
