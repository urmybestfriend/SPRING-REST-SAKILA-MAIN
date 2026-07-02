"""JSON schemas enforced via structured outputs (output_config.format).

Constraints follow the structured-outputs rules: every object declares
``additionalProperties: false`` and lists all properties as ``required``.
"""

_METHOD = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Method or function name."},
        "signature": {
            "type": "string",
            "description": "Full signature including parameters and return type.",
        },
        "description": {
            "type": "string",
            "description": "One or two sentences on what the method does.",
        },
        "visibility": {
            "type": "string",
            "enum": ["public", "protected", "private", "package-private", "n/a"],
        },
    },
    "required": ["name", "signature", "description", "visibility"],
    "additionalProperties": False,
}

_FILE_ANALYSIS = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Repository-relative path exactly as given in the input.",
        },
        "summary": {
            "type": "string",
            "description": "2-3 sentence summary of the file's purpose.",
        },
        "role": {
            "type": "string",
            "description": (
                "Architectural role, e.g. 'REST controller', 'JPA entity', "
                "'service implementation', 'configuration', 'build script'."
            ),
        },
        "key_methods": {
            "type": "array",
            "description": (
                "The significant public methods. Omit trivial getters/setters "
                "and boilerplate."
            ),
            "items": _METHOD,
        },
        "dependencies": {
            "type": "array",
            "description": (
                "Notable internal collaborators or external libraries this "
                "file depends on."
            ),
            "items": {"type": "string"},
        },
        "complexity": {
            "type": "object",
            "properties": {
                "rating": {"type": "string", "enum": ["low", "medium", "high"]},
                "notes": {
                    "type": "string",
                    "description": (
                        "What drives the rating: branching, coupling, query "
                        "complexity, etc. Empty string if nothing notable."
                    ),
                },
            },
            "required": ["rating", "notes"],
            "additionalProperties": False,
        },
        "noteworthy": {
            "type": "array",
            "description": (
                "Anything a maintainer should know: design patterns, potential "
                "bugs, security considerations, TODOs, unusual idioms."
            ),
            "items": {"type": "string"},
        },
    },
    "required": [
        "path", "summary", "role", "key_methods",
        "dependencies", "complexity", "noteworthy",
    ],
    "additionalProperties": False,
}

BATCH_SCHEMA = {
    "title": "batch_analysis",
    "type": "object",
    "properties": {
        "files": {"type": "array", "items": _FILE_ANALYSIS},
    },
    "required": ["files"],
    "additionalProperties": False,
}

OVERVIEW_SCHEMA = {
    "title": "project_overview",
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Project name."},
        "purpose": {
            "type": "string",
            "description": "What the project does and who it serves, 2-4 sentences.",
        },
        "architecture": {
            "type": "string",
            "description": (
                "High-level architectural description: layering, major modules, "
                "how requests/data flow through the system."
            ),
        },
        "technologies": {
            "type": "array",
            "description": "Languages, frameworks, and significant libraries in use.",
            "items": {"type": "string"},
        },
        "key_components": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["name", "description"],
                "additionalProperties": False,
            },
        },
        "overall_complexity": {
            "type": "object",
            "properties": {
                "rating": {"type": "string", "enum": ["low", "medium", "high"]},
                "notes": {"type": "string"},
            },
            "required": ["rating", "notes"],
            "additionalProperties": False,
        },
        "observations": {
            "type": "array",
            "description": (
                "Cross-cutting observations: strengths, risks, missing pieces, "
                "improvement opportunities."
            ),
            "items": {"type": "string"},
        },
    },
    "required": [
        "name", "purpose", "architecture", "technologies",
        "key_components", "overall_complexity", "observations",
    ],
    "additionalProperties": False,
}
