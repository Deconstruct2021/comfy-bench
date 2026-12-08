from comfy_bench.privacy import find_privacy_issues, redact_text, safe_error_message


def test_redact_text_strips_paths_urls_and_addresses():
    raw = (
        "KSampler failed to load /home/privateuser/models/a.safetensors "
        "and C:\\Users\\privateuser\\models\\a.safetensors "
        "via http://10.1.2.3:8188/prompt"
    )
    cleaned = redact_text(raw)
    assert "KSampler" in cleaned
    assert "/home/" not in cleaned
    assert "privateuser" not in cleaned
    assert "10.1.2.3" not in cleaned
    assert "://" not in cleaned


def test_redact_keeps_versions():
    text = "pytorch 2.5.0+cu121 python 3.12.0"
    assert redact_text(text) == text


def test_safe_error_drops_text_that_still_looks_private():
    message = safe_error_message("boom /home/privateuser/x")
    assert "/home/" not in message
    assert find_privacy_issues(message) == []


def test_find_privacy_issues_codes_do_not_echo_the_secret():
    issues = find_privacy_issues("see /tmp/secret/model.bin and 10.9.8.7")
    assert "absolute-path" in issues
    assert "ipv4" in issues
    assert all("secret" not in issue for issue in issues)
    assert find_privacy_issues("checkpoints/your-checkpoint.safetensors") == []
    assert find_privacy_issues("a red cube on a grey background") == []
