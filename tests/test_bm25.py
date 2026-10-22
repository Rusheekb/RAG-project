from rag.retrieval.bm25 import BM25Index, tokenize

CORPUS = [
    "the walrus operator assigns inside expressions",
    "use four spaces per indentation level",
    "f-strings evaluate expressions inside braces",
]


def test_tokenize_drops_stopwords_and_keeps_dunder_names():
    assert tokenize("What is the __init__ method?") == ["__init__", "method"]


def test_exact_term_ranks_first():
    index = BM25Index(CORPUS)
    assert index.search("walrus", k=3)[0][0] == 0
    assert index.search("indentation spaces", k=3)[0][0] == 1


def test_rare_terms_weigh_more_than_common_ones():
    index = BM25Index(CORPUS)
    assert index.idf["walrus"] > index.idf["expressions"]


def test_no_match_returns_nothing():
    assert BM25Index(CORPUS).search("kubernetes", k=3) == []
