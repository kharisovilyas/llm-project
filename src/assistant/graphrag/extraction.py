"""Извлечение сущностей и связей из чанка. Требование FR-1."""

from collections.abc import Iterator

from pydantic import BaseModel, ValidationError

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)


class _EntityRow(BaseModel):
    type: str
    name: str


class _RelationRow(BaseModel):
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class _Extraction(BaseModel):
    entities: list[_EntityRow]
    relations: list[_RelationRow]


def _installed_parts(text: str) -> Iterator[Relation]:
    """Читает однозначные строки перечня деталей в разделе состава узлов."""
    model = None
    in_parts = False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            in_parts = line.casefold() == "## состав узлов"
            model = None
        elif in_parts and "установлены следующие узлы" in line.casefold():
            models = [code for code in find_codes(line) if code_type(code) == "Model"]
            model = Entity("Model", models[0]) if len(models) == 1 else None
        elif model and line.startswith("- ") and "деталь" in line.casefold():
            parts = [code for code in find_codes(line) if code_type(code) == "Part"]
            if len(parts) == 1:
                yield Relation(model, "HAS_PART", Entity("Part", parts[0]))


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Извлекает факты по схеме и проверяет коды по исходному фрагменту."""
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    vocab = vocabulary()
    signatures = "\n".join(f"{a} -{kind}-> {b}" for kind, (a, b) in RELATION_SIGNATURES.items())
    names = "\n".join(f"{kind}: {', '.join(values)}" for kind, values in vocab.items())
    codes = set(find_codes(chunk.text))
    hint = ""
    if chunk.doc_id.startswith("report_"):
        models = ", ".join(sorted(code for code in codes if code_type(code) == "Model"))
        hint = (
            f"Значение subject для FAILED скопируй точно: {models}. "
            "Это отчёт о фактическом отказе. Из строки «Оборудование» возьми модель; "
            "из диагностики — узел. Запиши связь FAILED от модели к узлу. "
            "Пример: «GS 999, отказ узла компрессор» даёт Model:GS-999 -FAILED-> Component:компрессор.\n"
        )
    messages = [
        {
            "role": "system",
            "content": (
                "Извлеки факты только из данного фрагмента. Перечисли сущности и все явно описанные связи. "
                "Типы сущностей: "
                + ", ".join(ENTITY_TYPES)
                + ". Имена из словаря:\n"
                + names
                + "\nНаправления связей:\n"
                + signatures
                + "\nПример записи связи для «P-8800 снята, вместо неё ставят P-8800B»: "
                '{"subject":"P-8800","subject_type":"Part","type":"REPLACED_BY",'
                '"object":"P-8800B","object_type":"Part"}. '
                "subject — начало стрелки, object — конец. Для поставщика subject — деталь, object — поставщик. "
                "В руководстве для каждой строки состава узлов извлекай HAS_PART, IS_A, SUPPLIED_BY. "
                "FAILED означает диагностированный отказ при выезде; описание кода ошибки даёт INDICATES. "
                "Код ошибки, устраняемой регламентом, связан с регламентом через FIXED_BY. "
                "При отсутствии фактов верни пустые списки. Не переноси значения из примера."
            ),
        },
        {
            "role": "user",
            "content": hint + "Коды фрагмента: " + ", ".join(sorted(codes)) + "\nДокумент:\n" + chunk.text,
        },
    ]
    for _ in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=8192)
        try:
            parsed = _Extraction.model_validate_json(response.content)
            break
        except ValidationError:
            messages.append({"role": "user", "content": "Верни полный JSON по схеме, включая оба списка."})
    else:
        return result

    def grounded(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, vocab)
        if name is None or (kind in CODE_TYPES and name not in codes):
            return None
        return Entity(kind, name)

    entities = set()
    relations = set()
    for row in parsed.entities:
        entity = grounded(row.type, row.name)
        if entity is None:
            result.dropped += 1
        else:
            entities.add(entity)
    for fact in parsed.relations:
        subject = grounded(fact.subject_type, fact.subject)
        obj = grounded(fact.object_type, fact.object)
        if subject is None or obj is None:
            result.dropped += 1
            continue
        relation = Relation(subject, fact.type, obj)
        if not relation.matches_schema():
            result.dropped += 1
            continue
        entities.update((subject, obj))
        relations.add(relation)
    for relation in _installed_parts(chunk.text):
        entities.update((relation.subject, relation.object))
        relations.add(relation)
    result.entities = sorted(entities, key=lambda entity: entity.node_id)
    result.relations = sorted(relations, key=lambda rel: (rel.subject.node_id, rel.type, rel.object.node_id))
    return result
