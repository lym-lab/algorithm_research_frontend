from n038b.security import benchmark_security, dh_roundtrip, ecc_roundtrip, elgamal_roundtrip, rsa_roundtrip


def test_security_roundtrips():
    message = b"N038 role B security controls"
    assert ecc_roundtrip(message) == message
    assert rsa_roundtrip(message) == message
    assert dh_roundtrip(message) == message
    assert elgamal_roundtrip(message) == message


def test_security_benchmark_records_success():
    results = benchmark_security(b"watermark", repeats=1)
    assert len(results) == 4
    assert all(row.success for row in results)

