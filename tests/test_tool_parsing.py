from finance_agent.core.tool_parsing import extract_tool_calls


def test_parse_xml_json_tool_call() -> None:
    content = '<xml>\n  {"name": "list_documents", "arguments": {}}\n</xml>'
    calls = extract_tool_calls(content)
    assert len(calls) == 1
    assert calls[0]["name"] == "list_documents"
    assert calls[0]["args"] == {}


def test_parse_nested_function_xml() -> None:
    content = (
        "<xml>\n  <function>\n    <name>search</name>\n"
        '    <arguments>{"query": "operating income"}</arguments>\n'
        "  </function>\n</xml>"
    )
    calls = extract_tool_calls(content)
    assert calls[0]["name"] == "search"
    assert calls[0]["args"]["query"] == "operating income"


def test_parse_bare_json_tool_call() -> None:
    content = (
        '{"name": "search", "arguments": {"query": "operating income Q1 2023", '
        '"doc_ids": ["ULTA_2023_Q1"]}}'
    )
    calls = extract_tool_calls(content)
    assert calls[0]["name"] == "search"
    assert calls[0]["args"]["doc_ids"] == ["ULTA_2023_Q1"]
