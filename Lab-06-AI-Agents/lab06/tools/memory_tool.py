import sqlite3
import re

from contextlib import closing
from langchain_core.tools import tool
from lab06.config import MEMORY_DB


# Create the SQLite database and table
def initialize_memory():

    MEMORY_DB.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with closing(sqlite3.connect(MEMORY_DB)) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS user_memory (
                memory_key TEXT PRIMARY KEY,
                memory_value TEXT NOT NULL
            )
        """)

        connection.commit()


# Save or update user information
def save_memory(key, value):

    initialize_memory()

    with closing(sqlite3.connect(MEMORY_DB)) as connection:

        connection.execute("""
            INSERT OR REPLACE INTO user_memory
            (memory_key, memory_value)
            VALUES (?, ?)
        """, (key, value))

        connection.commit()


# Identify useful information in the user's message
def remember_information(query):

    text = query.strip().rstrip(".!")

    patterns = [
        (
            "name",
            r"(?:my name is|call me)\s+([^.!?;\n]+)"
        ),
        (
            "university",
            r"(?:my university is|i study at)\s+([^.!?;\n]+)"
        ),
        (
            "course",
            r"(?:i study|i am studying|i'm studying|my course is)\s+([^.!?;\n]+)"
        ),
        (
            "interest",
            r"(?:i like|my hobby is|my interest is)\s+([^.!?;\n]+)"
        )
    ]

    for key, pattern in patterns:

        match = re.fullmatch(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:

            value = match.group(1).strip()

            if value and len(value) <= 100:

                save_memory(key, value)

                return f"{key}: {value}"

    return None


# Search previously stored information
@tool
def search_memory(query: str) -> str:
    """Search saved user information such as name,
    course, university or interest. Use 'all' to
    retrieve all saved information."""

    initialize_memory()

    with closing(sqlite3.connect(MEMORY_DB)) as connection:

        rows = connection.execute("""
            SELECT memory_key, memory_value
            FROM user_memory
            ORDER BY memory_key
        """).fetchall()

    if not rows:
        return "No saved memories found."

    query = query.lower().strip()

    keywords = {
        "name": ["name", "called", "who am i"],
        "course": ["course", "degree", "study",
                   "studying", "programme", "program", "subject"],
        "university": ["university", "college",
                       "campus", "where do i study"],
        "interest": ["interest", "hobby", "hobbies",
                     "like", "enjoy"]
    }

    if (
        query == "all"
        or "about me" in query
        or "everything" in query
    ):

        matches = rows

    else:

        matches = [
            (key, value)
            for key, value in rows
            if any(
                word in query
                for word in keywords.get(key, [])
            )
        ]

    if not matches:
        return "No matching information was found in memory."

    return "\n".join(
        f"{key}: {value}"
        for key, value in matches
    )