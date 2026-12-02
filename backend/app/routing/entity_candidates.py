import re


KNOWN_ENTITIES = (
    "FastAPI",
    "Pydantic",
    "Starlette",
    "OpenAPI",
    "Swagger",
    "HTTPX",
    "WebSockets",
    "OAuth2",
    "JSON Schema",
    "ORJSONResponse",
    "Uvicorn",
)


def extract_known_entity_candidates(query: str) -> list[str]:
    """Find known entity names in the order they occur in the query.

    This is a lightweight baseline, not a replacement for NER or entity
    linking. Each canonical name is returned at most once. Word boundaries
    prevent partial matches inside longer identifiers.
    """
    if not query or not query.strip():
        return []

    matches = []

    for priority, entity in enumerate(KNOWN_ENTITIES):
        pattern = re.compile(
            rf"(?<!\w){re.escape(entity)}(?!\w)",
            re.IGNORECASE,
        )
        match = pattern.search(query)

        if match:
            matches.append(
                (match.start(), -len(entity), priority, entity)
            )

    matches.sort()

    return [
        entity
        for _, _, _, entity in matches
    ]
