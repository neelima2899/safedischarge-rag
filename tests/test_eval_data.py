from eval.validate_questions import DEV, TEST, validate


def test_eval_sets_are_valid():
    dev, p_dev = validate(DEV)
    test, p_test = validate(TEST)
    assert not p_dev and not p_test, p_dev + p_test
    assert not {r["doc"] for r in dev} & {r["doc"] for r in test}, "a test note leaked into dev"
    assert len(dev) + len(test) >= 200
