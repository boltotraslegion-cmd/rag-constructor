from rag_constructor.storage import hash_bytes, hash_canonical, hash_file


def test_hash_bytes_is_sha256_hex() -> None:
    digest = hash_bytes(b"hello")

    assert digest == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_hash_file_matches_hash_bytes(tmp_path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.7 fake body")

    assert hash_file(pdf) == hash_bytes(b"%PDF-1.7 fake body")


def test_hash_canonical_is_deterministic() -> None:
    value = {"b": [1, 2], "a": {"x": "y"}}

    assert hash_canonical(value) == hash_canonical(value)
    assert len(hash_canonical(value)) == 64


def test_hash_canonical_ignores_key_order() -> None:
    first = {"a": 1, "b": {"c": 2, "d": 3}}
    second = {"b": {"d": 3, "c": 2}, "a": 1}

    assert hash_canonical(first) == hash_canonical(second)


def test_hash_canonical_changes_with_content() -> None:
    assert hash_canonical({"a": 1}) != hash_canonical({"a": 2})
