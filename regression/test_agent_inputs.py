"""Дополнительные проверки команды. Запуск: make test ARGS=regression."""

import pytest

from assistant.agent.agent import run_agent
from assistant.agent.tools import build_tools
from assistant.infra.testing import FakeLLM
from tests.contract.test_tools_and_agent import ORDER, Tools, call

pytest_plugins = ["tests.contract.conftest"]


@pytest.mark.parametrize("name", ["search_knowledge", "summarize_topic"])
@pytest.mark.parametrize("question", [None, "", " \t\n"], ids=["null", "empty", "whitespace"])
def test_search_tools_reject_empty_questions_without_calling_the_model(kb, erp, name, question):
    llm = FakeLLM([])
    result = build_tools(kb, llm, erp)[name](question=question)
    assert result.keys() == {"error"} and result["error"]
    assert not llm.requests


@pytest.mark.parametrize(
    ("written", "qty", "needs_confirmation"),
    [
        ("1 200", 1200, True),
        ("1\u00a0200", 1200, True),
        ("1\u202f200", 1200, True),
        ("1 200", 1, False),
        ("1 200", 200, False),
        ("1,5", 1, False),
        ("-1 200", 200, False),
    ],
)
def test_order_checks_the_whole_written_quantity(written, qty, needs_confirmation):
    tools = Tools()
    order = {**ORDER, "qty": qty}
    llm = FakeLLM([call("create_service_order", **order)])

    result = run_agent(f"Закажи {written} штук P-1042B для AR-210, склад Казань.", llm, tools.as_dict())

    assert tools.count("create_service_order") == 0
    assert result.needs_confirmation is needs_confirmation
    if needs_confirmation:
        assert result.pending_action == {"tool": "create_service_order", "args": order}
    else:
        assert result.pending_action is None and result.answer == "Сколько штук заказать?"


@pytest.mark.parametrize(
    ("request_text", "qty", "created"),
    [
        ("Закажи P-1042B до 900 рублей", 900, False),
        ("Закажи P-1042B, цена 2 630 ₽", 2630, False),
        ("Закажи P-1042B, цена 99 руб., нужно 2шт.", 99, False),
        ("Закажи P-1042B, цена 99 руб., нужно 2шт.", 2, True),
        ("Закажи по 12 штук P-1042B", 12, True),
    ],
)
def test_confirmed_order_distinguishes_quantity_from_price(request_text, qty, created):
    order = {**ORDER, "qty": qty}
    tools = Tools()
    llm = FakeLLM([call("create_service_order", **order)])
    result = run_agent(f"{request_text} для AR-210, склад Казань.", llm, tools.as_dict(), confirm=True)
    assert tools.count("create_service_order") == int(created)
    if not created:
        assert result.answer == "Сколько штук заказать?"


@pytest.mark.parametrize("invented", ["999,99 ₽", "999.99 руб.", "2 630,50 руб."])
def test_decimal_price_is_checked_against_the_erp_result(invented):
    tools = Tools()
    corrected = "Цена 2\u202f630,00 ₽."
    llm = FakeLLM([call("get_price", part_id="P-1042B"), f"Цена {invented}", corrected])

    result = run_agent("Сколько стоит P-1042B?", llm, tools.as_dict())

    assert len(llm.requests) == 3
    assert result.answer == corrected and not result.refused
