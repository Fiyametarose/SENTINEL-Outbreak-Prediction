import os

os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://sentinel:test-only@localhost:5432/sentinel_test",
)
os.environ.setdefault(
    "SECRET_KEY",
    "test-only-secret-key-that-is-never-used-outside-tests",
)
