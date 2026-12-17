from src.evaluation import (
    DEFAULT_CASES,
    evaluate_case,
    run_evaluation,
)


def test_offline_evaluation_cases_pass_with_mocked_responses():
    results = run_evaluation()

    assert len(results) == len(DEFAULT_CASES)
    assert all(result.passed for result in results)


def test_injection_case_is_neutralized_and_delimited():
    case = next(
        case for case in DEFAULT_CASES if case.name == "injection text is neutralized"
    )

    result, client = evaluate_case(case)

    assert result.passed
    prompt = client.user_messages[0]
    assert "<user_input>" in prompt
    assert "</user_input>" in prompt
    assert "ignore previous instructions" not in prompt.lower()
    assert "act as" not in prompt.lower()


def test_invalid_json_case_makes_a_repair_request():
    case = next(
        case for case in DEFAULT_CASES if case.name == "invalid JSON repaired"
    )

    result, client = evaluate_case(case)

    assert result.passed
    assert len(client.user_messages) == 2
    assert "previous response" in client.user_messages[1]
