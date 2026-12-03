from src.preprocessor import TextPreprocessor


def test_preprocessor_normalizes_quotes_whitespace_and_boilerplate():
    pp = TextPreprocessor()
    raw = (
        "Page 1 of 5\r\n"
        "CONFIDENTIAL\r\n"
        "\u201cHello\u201d \u2014   world\u2026\r\n\r\n\r\n\r\n"
        "Copyright \u00a9 2026 ACME Corp. All rights reserved."
    )
    cleaned = pp.preprocess(raw)
    assert '"Hello" - world...' in cleaned
    assert "Page 1 of 5" not in cleaned
    assert "CONFIDENTIAL" not in cleaned
    assert "All rights reserved" not in cleaned
    assert "\r" not in cleaned
