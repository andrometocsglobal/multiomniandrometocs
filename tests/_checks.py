COUNT = [0]


def eq(a, b, msg=""):
    COUNT[0] += 1
    assert a == b, f"{msg}: {a!r} != {b!r}"


def close(a, b, rel=1e-10, msg=""):
    COUNT[0] += 1
    a, b = float(a), float(b)
    assert abs(a - b) <= rel * max(1.0, abs(b)), f"{msg}: {a!r} vs {b!r}"


def ok(c, msg=""):
    COUNT[0] += 1
    assert c, msg
