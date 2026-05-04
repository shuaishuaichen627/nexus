"""Heuristics for automatic RAG backfill after a weak first answer."""

from __future__ import annotations

from core.config import Settings
from services.agent_graph import (
    _reply_suggests_missing_grounding,
    _user_query_suggests_internal_doc,
)


def test_user_doc_question_detects_pdf_and_main_content() -> None:
    s = Settings.model_construct(rag_heuristic_keywords="规章,查询")
    assert _user_query_suggests_internal_doc("A_Fast paper 的 PDF 主要内容是什么", s)
    assert _user_query_suggests_internal_doc("公司规章怎么说？", s)


def test_user_doc_question_false_on_smalltalk() -> None:
    s = Settings.model_construct(rag_heuristic_keywords="规章")
    assert not _user_query_suggests_internal_doc("hi", s)


def test_missing_grounding_detects_title_inference() -> None:
    t = "目前公开网络中未检索到该标题对应的论文，上述是基于标题的推断。"
    assert _reply_suggests_missing_grounding(t)


def test_missing_grounding_false_on_confident_answer() -> None:
    t = "根据内部制度第三条，离职账号须在当日 18:00 前回收。"
    assert not _reply_suggests_missing_grounding(t)
