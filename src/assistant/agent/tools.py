"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

QUESTION = {"type": "string", "description": "Вопрос пользователя."}
PART_ID = {"type": "string", "description": "Артикул детали, например P-1042B."}
WAREHOUSE = {"type": "string", "enum": WAREHOUSES}


def _tool_schema(name: str, description: str, **properties: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOL_SCHEMAS = [
    _tool_schema("search_knowledge", "Найти конкретные факты в базе знаний.", question=QUESTION),
    _tool_schema("summarize_topic", "Собрать обзор по сводкам базы знаний.", question=QUESTION),
    _tool_schema("check_stock", "Узнать остаток детали на складе.", part_id=PART_ID, warehouse=WAREHOUSE),
    _tool_schema("get_price", "Узнать цену детали в рублях.", part_id=PART_ID),
    _tool_schema(
        "create_service_order",
        "Оформить сервисный заказ на деталь после подтверждения пользователя.",
        model={"type": "string", "description": "Код модели оборудования, например AR-210."},
        part_id=PART_ID,
        qty={"type": "integer", "minimum": 1},
        warehouse=WAREHOUSE,
    ),
]


def _typed_code(value: str, expected_type: str) -> str | None:
    code = normalize_code(value) if isinstance(value, str) else None
    return code if code and code_type(code) == expected_type else None


def _call_erp(method: Callable[..., dict], part_id: str, *args: str | int) -> dict:
    try:
        return method(part_id, *args)
    except ErpNotFound:
        return {"error": f"Деталь {part_id} не найдена в ERP (данных нет)."}
    except ErpRejected as exc:
        return {"error": str(exc)}


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Связывает инструменты с поиском и ERP. Повторные запросы к ERP делает агент."""

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Введите непустой вопрос."}
        result = local_search(question, kb, llm)
        return {"answer": result.text, "facts": result.facts, "sources": result.sources, "refused": result.refused}

    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Введите непустой вопрос."}
        result = global_search(question, kb, llm)
        return {"answer": result.text, "sources": result.sources, "refused": result.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        part = _typed_code(part_id, "Part")
        if part is None:
            return {"error": "Укажите артикул детали в формате P-1042 или P-1042B."}
        if warehouse not in WAREHOUSES:
            return {"error": "Выберите склад из списка: " + ", ".join(WAREHOUSES) + "."}
        return _call_erp(erp.get_stock, part, warehouse)

    def get_price(part_id: str) -> dict:
        part = _typed_code(part_id, "Part")
        if part is None:
            return {"error": "Укажите артикул детали в формате P-1042 или P-1042B."}
        return _call_erp(erp.get_price, part)

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str) -> dict:
        part = _typed_code(part_id, "Part")
        if part is None:
            return {"error": "Укажите артикул детали в формате P-1042 или P-1042B."}
        if warehouse not in WAREHOUSES:
            return {"error": "Выберите склад из списка: " + ", ".join(WAREHOUSES) + "."}
        if type(qty) is not int or qty <= 0:
            return {"error": "Количество должно быть целым числом больше нуля."}
        equipment = _typed_code(model, "Model")
        if equipment is None:
            return {"error": "Укажите код модели оборудования, например AR-210."}
        return _call_erp(erp.create_order, part, warehouse, qty, equipment)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
