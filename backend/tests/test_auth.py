import pytest

from auth import hash_password, verify_password


def test_password_hashing_round_trip():
    hashed = hash_password("research-passphrase")

    assert hashed != "research-passphrase"
    assert verify_password("research-passphrase", hashed)
    assert not verify_password("incorrect-password", hashed)
    assert not verify_password("research-passphrase", "not-a-bcrypt-hash")


def test_password_length_is_checked_in_utf8_bytes():
    with pytest.raises(ValueError, match="12 and 72 UTF-8 bytes"):
        hash_password("short")
    with pytest.raises(ValueError, match="12 and 72 UTF-8 bytes"):
        hash_password("é" * 37)
