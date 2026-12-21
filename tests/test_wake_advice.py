from app.voice.diagnostics import _wake_advice


def test_one_strong_attempt_does_not_set_sensitivity():
    assert "No reliable" in _wake_advice([.043, .169, .467, .453, .887], .001, .50, 0)


def test_suggestion_uses_multiple_attempts():
    advice = _wake_advice([.151, .426, .981, .370, .439], .004, .50, 0)
    assert "0.37" in advice and "4/5" in advice


def test_no_change_when_detection_is_consistent():
    assert "All peaks" in _wake_advice([.495, .473, .485, .972, .821], .001, .25, 0)


def test_no_change_at_floor_or_with_uncertain_audio():
    scores = [.177, .108, .209, .462, .281]
    assert "No reliable" in _wake_advice(scores, .001, .25, 0)
    assert "Background" in _wake_advice(scores, .30, .25, 0)
    assert "Repeat" in _wake_advice(scores, .001, .25, 1)
