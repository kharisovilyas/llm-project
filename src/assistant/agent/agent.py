"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable
from decimal import Decimal

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

MISSING = "В базе знаний не найдено."
UNAVAILABLE = "Данные ERP получить не удалось."
SYSTEM = (
    "Ты диспетчер сервисной службы. Конкретные факты ищи через search_knowledge, обзоры через summarize_topic. "
    "Цену и остаток узнавай через get_price и check_stock. Если артикул неизвестен, сначала найди его "
    "по исходному вопросу и учти замены. Для оформления заказа используй create_service_order. "
    "Если клиент не назвал количество, уточни его. Отвечай по результатам инструментов. "
    "Цены указывай в рублях, остатки в штуках. Различай отсутствие данных и нулевой остаток."
)
NUMBER = r"(?<![\w.,-])-?(?:\d{1,3}(?:[ \xa0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?!\d)"
PRICE_IN_TEXT = re.compile(rf"{NUMBER}\s*(?:₽|руб\w*)", re.I)
QUANTITY_NUMBER = re.compile(rf"({NUMBER})(\w*)")
MEASURE = re.compile(rf"({NUMBER})\s*(руб|₽|шт|единиц)", re.I)
ORDER_ID = re.compile(r"\bSO-\d+\b", re.I)


def _quantity_named(question: str, qty: object) -> bool:
    if type(qty) is not int or qty <= 0:
        return False
    # Убираем даже небрежно записанные коды вроде «AR 210».
    prose = re.sub(
        r"\b[a-zа-я]{1,2}[- ]?\d{2,4}[a-zа-я]?\b",
        lambda match: " " if normalize_code(match[0]) else match[0],
        question,
        flags=re.I,
    )
    prose = PRICE_IN_TEXT.sub(" ", prose)
    return any(
        suffix.lower() in {"", "шт", "штук", "штуки", "штука", "штуку"} and "".join(number.split()) == str(qty)
        for number, suffix in QUANTITY_NUMBER.findall(prose)
    )


def _order_args_valid(args: dict, codes: set[str]) -> bool:
    if set(args) != {"part_id", "qty", "model", "warehouse"}:
        return False
    model = normalize_code(args["model"]) if isinstance(args["model"], str) else None
    part = normalize_code(args["part_id"]) if isinstance(args["part_id"], str) else None
    if not model or model not in codes or code_type(model) != "Model" or not part or code_type(part) != "Part":
        return False
    for schema in TOOL_SCHEMAS:
        function = schema["function"]
        if function["name"] == "create_service_order":
            return args["warehouse"] in function["parameters"]["properties"]["warehouse"]["enum"]
    return isinstance(args["warehouse"], str) and bool(args["warehouse"].strip())


def _call_tool(call: ToolCall, tool: Callable[..., dict]) -> dict:
    for attempt in range(3):
        try:
            return tool(**call.arguments)
        except TypeError:
            return {"error": "Проверь имена, типы и обязательные аргументы инструмента."}
        except ErpUnavailable:
            if attempt == 2:
                return {"error": UNAVAILABLE}
    raise AssertionError("Недостижимая ветвь")


def _grounded(text: str, codes: set[str], steps: list[ToolStep]) -> bool:
    if not set(find_codes(text)) <= codes:
        return False
    results = [s.result for s in steps if s.result and not s.error]
    orders = {r.get("order_id") for r in results}
    if any(order.upper() not in orders for order in ORDER_ID.findall(text)):
        return False
    for number, unit in MEASURE.findall(text):
        field = "price_rub" if unit.lower() in {"руб", "₽"} else "qty"
        amount = Decimal("".join(number.split()).replace(",", "."))
        if not any(r.get(field) == amount for r in results):
            return False
    return True


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Выполняет ограниченную последовательность вызовов с проверкой фактов и подтверждением заказа."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    outcome = AgentResult("", [])
    codes = set(find_codes(question))
    cache = {}
    corrected = False
    while len(outcome.steps) < max_steps:
        reply = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(reply.as_message())
        if not reply.tool_calls:
            successful = [s.result for s in outcome.steps if s.result and not s.error]
            refused = successful and all(r.get("refused") for r in successful)
            if refused or not reply.content.strip() or MISSING[:-1].lower() in reply.content.lower():
                break
            if _grounded(reply.content, codes, outcome.steps):
                outcome.answer = reply.content
                return outcome
            if corrected:
                break
            corrected = True
            messages.append({"role": "user", "content": "Исправь ответ: используй только подтверждённые коды и числа."})
            continue
        for call in reply.tool_calls:
            if len(outcome.steps) >= max_steps:
                break
            args = call.arguments
            step = ToolStep(call.name, args)
            outcome.steps.append(step)
            key = (call.name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if call.name not in tools or "_raw" in args:
                result = {"error": "Неизвестный инструмент или некорректные аргументы."}
            elif "part_id" in args and (
                not isinstance(args["part_id"], str) or normalize_code(args["part_id"]) not in codes
            ):
                result = {"error": "Номер детали не подтверждён. Вызови search_knowledge."}
            elif call.name == "create_service_order" and not _quantity_named(question, args.get("qty")):
                outcome.answer = "Сколько штук заказать?"
                step.error = outcome.answer
                return outcome
            elif call.name == "create_service_order" and not _order_args_valid(args, codes):
                result = {"error": "Проверь модель, деталь и склад перед оформлением заказа."}
            elif call.name == "create_service_order" and not confirm:
                outcome.needs_confirmation = True
                outcome.pending_action = {"tool": call.name, "args": args}
                outcome.answer = (
                    f"Подтвердите заказ: {args.get('part_id')}, {args['qty']} шт., склад {args.get('warehouse')}."
                )
                step.error = "Ожидается подтверждение."
                return outcome
            else:
                if key not in cache:
                    cache[key] = _call_tool(call, tools[call.name])
                result = cache[key]
            step.result = result
            step.error = result.get("error")
            messages.append(tool_message(call, result))
            if step.error == UNAVAILABLE:
                outcome.answer = UNAVAILABLE
                return outcome
            if not step.error:
                codes.update(find_codes(json.dumps(result, ensure_ascii=False)))
                outcome.sources = sorted(set(outcome.sources).union(result.get("sources", [])))
                if call.name == "create_service_order" and result.get("order_id"):
                    outcome.answer = f"Заказ {result['order_id']} создан."
                    return outcome
    if len(outcome.steps) >= max_steps:
        observations = [json.dumps(s.result, ensure_ascii=False) for s in outcome.steps if s.result and not s.error]
        outcome.answer = "Достигнут лимит шагов. Работа прервана. " + " ".join(dict.fromkeys(observations))
    else:
        outcome.answer = MISSING
        outcome.refused = True
    return outcome
