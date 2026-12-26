"""Systematic, primitive narrow-sense binary BCH(511, 175)."""

from functools import lru_cache

N, K, PAYLOAD, T = 511, 175, 150, 46
PARITY = N - K
PRIMITIVE = 0x211  # x^9 + x^4 + 1, MATLAB's GF(2^9) default


def field_tables():
    powers = []
    logarithms = [0] * (N + 1)
    value = 1
    for exponent in range(N):
        powers.append(value)
        logarithms[value] = exponent
        value <<= 1
        if value > N:
            value ^= PRIMITIVE
    return powers * 2, logarithms


EXP, LOG = field_tables()


def multiply(a, b):
    return EXP[LOG[a] + LOG[b]] if a and b else 0


def generator():
    roots = set()
    for exponent in range(1, 2 * T + 1):
        while exponent not in roots:
            roots.add(exponent)
            exponent = 2 * exponent % N
    polynomial = [1]
    for exponent in sorted(roots):
        root = EXP[exponent]
        coefficients = [0] * (len(polynomial) + 1)
        for index, value in enumerate(polynomial):
            coefficients[index] ^= multiply(root, value)
            coefficients[index + 1] ^= value
        polynomial = coefficients
    if len(polynomial) != PARITY + 1 or set(polynomial) != {0, 1}:
        raise ArithmeticError("Generator does not match BCH(511, 175)")
    return sum(bit << degree for degree, bit in enumerate(polynomial))


GENERATOR = generator()


def remainder(word):
    while word.bit_length() > PARITY:
        word ^= GENERATOR << (word.bit_length() - PARITY - 1)
    return word


def to_bits(word, length):
    return tuple(map(int, format(word, f"0{length}b")))


def from_bits(bits, length):
    if len(bits) != length or any(bit not in (0, 1) for bit in bits):
        raise ValueError(f"Expected {length} binary bits")
    return int("".join(str(int(bit)) for bit in bits), 2)


def encode(payload):
    message = from_bits(payload, PAYLOAD) << (N - PAYLOAD)
    return to_bits(message ^ remainder(message), N)


def syndromes(word):
    positions = []
    while word:
        lowest = word & -word
        positions.append(lowest.bit_length() - 1)
        word ^= lowest
    values = [0] * (2 * T + 1)
    for exponent in range(1, len(values)):
        if exponent % 2 == 0:
            prior = values[exponent // 2]
            values[exponent] = multiply(prior, prior)
        else:
            for position in positions:
                values[exponent] ^= EXP[(exponent * position) % N]
    return values[1:]


def error_locator(values):
    """Berlekamp–Massey, with polynomial coefficients in ascending order."""
    locator = [1] + [0] * len(values)
    previous = locator.copy()
    degree, shift, last = 0, 1, 1
    for index, syndrome in enumerate(values):
        discrepancy = syndrome
        for offset in range(1, degree + 1):
            discrepancy ^= multiply(locator[offset], values[index - offset])
        if discrepancy == 0:
            shift += 1
            continue
        old = locator.copy()
        scale = EXP[(LOG[discrepancy] - LOG[last]) % N]
        for offset in range(len(locator) - shift):
            locator[offset + shift] ^= multiply(scale, previous[offset])
        if 2 * degree <= index:
            degree = index + 1 - degree
            previous, last, shift = old, discrepancy, 1
        else:
            shift += 1
    return locator[:degree + 1]


@lru_cache(maxsize=4096)
def decode(bits):
    """Return the payload and corrected error count, or None on decoder failure.

    As in systematic BCH decoders, failed blocks return the received message
    positions so the caller can still measure BER, along with the failure flag.
    """
    word = from_bits(bits, N)
    if remainder(word) == 0:
        return to_bits(word >> (N - PAYLOAD), PAYLOAD), 0
    locator = error_locator(syndromes(word))
    degree = len(locator) - 1
    if 1 <= degree <= T:
        # Chien search over inverse powers of the primitive field element.
        terms = [(i, LOG[value]) for i, value in enumerate(locator) if i and value]
        errors = 0
        for position in range(N):
            evaluation = 1
            for offset, logarithm in terms:
                evaluation ^= EXP[(logarithm - offset * position) % N]
            if evaluation == 0:
                errors |= 1 << position
        if errors.bit_count() == degree and remainder(word ^ errors) == 0:
            return to_bits((word ^ errors) >> (N - PAYLOAD), PAYLOAD), degree
    return to_bits(word >> (N - PAYLOAD), PAYLOAD), None
