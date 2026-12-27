from n019_service.backend import select_target_key


def test_target_selection_is_deterministic() -> None:
    common = {
        "seed": 42,
        "input_sha256": "ab" * 32,
        "method_id": "n019",
    }
    keys = ["300", "100", "200"]
    first = select_target_key(keys, **common)
    second = select_target_key(list(reversed(keys)), **common)
    assert first == second


def test_target_selection_changes_with_input_or_seed() -> None:
    keys = [str(index) for index in range(100)]
    base = select_target_key(
        keys,
        seed=42,
        input_sha256="00" * 32,
        method_id="n019",
    )[0]
    changed_input = select_target_key(
        keys,
        seed=42,
        input_sha256="01" * 32,
        method_id="n019",
    )[0]
    changed_seed = select_target_key(
        keys,
        seed=43,
        input_sha256="00" * 32,
        method_id="n019",
    )[0]
    assert len({base, changed_input, changed_seed}) >= 2
