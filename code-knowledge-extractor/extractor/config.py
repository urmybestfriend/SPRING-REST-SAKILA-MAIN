"""Configuration for the extraction pipeline."""

from dataclasses import dataclass, field

# File extensions treated as source/config worth analyzing.
DEFAULT_EXTENSIONS = {
    ".java", ".kt", ".kts", ".scala", ".groovy",
    ".py", ".ts", ".tsx", ".js", ".jsx",
    ".go", ".rb", ".rs", ".cs", ".php", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".sql", ".gradle", ".xml", ".yml", ".yaml", ".properties", ".toml",
    ".sh", ".bat", ".ps1", ".md",
}

# Well-known extensionless files worth analyzing (matched case-insensitively).
DEFAULT_SPECIAL_FILENAMES = {
    "dockerfile", "makefile", "jenkinsfile", "gemfile", "rakefile", "procfile",
}

# Directories never worth descending into. (.github is intentionally NOT
# excluded — CI workflows are useful architectural signal.)
DEFAULT_EXCLUDED_DIRS = {
    ".git", ".gradle", ".idea", ".vscode", "__pycache__",
    "build", "target", "out", "dist", "node_modules", "vendor",
    "venv", ".venv", "code-knowledge-extractor",
}

# Skip individual files larger than this (bytes) — almost always generated.
MAX_FILE_BYTES = 200_000


@dataclass
class Settings:
    # Model served by NVIDIA's OpenAI-compatible endpoint.
    model: str = "openai/gpt-oss-120b"
    # Informational; recorded in the output metadata.
    backend: str = "nvidia"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    # Per-request budget for source content, in estimated tokens. Kept well
    # under the model's 128K context window, and small enough that each
    # batch's response JSON (plus the model's reasoning tokens) stays well
    # under the 32K output cap.
    batch_token_budget: int = 16_000
    # Hard cap on output (the endpoint's maximum for this model).
    max_output_tokens: int = 32_000
    # Estimated characters per token for source code. 3.5 is deliberately
    # conservative (code tokenizes denser than prose).
    chars_per_token: float = 3.5
    extensions: set = field(default_factory=lambda: set(DEFAULT_EXTENSIONS))
    special_filenames: set = field(
        default_factory=lambda: set(DEFAULT_SPECIAL_FILENAMES)
    )
    excluded_dirs: set = field(default_factory=lambda: set(DEFAULT_EXCLUDED_DIRS))
    max_file_bytes: int = MAX_FILE_BYTES

    def estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.chars_per_token) + 1
