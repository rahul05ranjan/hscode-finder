"""Offline tests: parsing and the baselines, using small made-up rows in the real formats."""

import numpy as np

from hscode_finder.baselines import EmbeddingKnn, TfidfKnn
from hscode_finder.baselines._vote import vote
from hscode_finder.data import Example, parse_cross_messages, parse_hscodecomp_row, remove_overlap


def test_parse_cross_row():
    msgs = [
        {"role": "user", "content": "What is the HTS US Code for a men's knitted cotton T-shirt?"},
        {"role": "assistant", "content": "HTS US Code -> 6109.10.0012\nReasoning -> Knitted, cotton ..."},
    ]
    ex = parse_cross_messages(msgs)
    assert ex == Example(text="a men's knitted cotton T-shirt", code="6109100012", source="cross")


def test_parse_cross_row_without_code():
    msgs = [
        {"role": "user", "content": "What is the HTS US Code for widgets?"},
        {"role": "assistant", "content": "I am not sure."},
    ]
    assert parse_cross_messages(msgs) is None


def test_parse_hscodecomp_row_pads_code():
    row = {
        "product_name": "Live breeding horse",
        "product_attributes": "Breed: Arabian",
        "cate_lv1_desc": "Animals",
        "cate_lv2_desc": "Horses",
        "cate_lv3_desc": None,
        "hs_code": 101210000,
    }
    ex = parse_hscodecomp_row(row)
    assert ex.code == "0101210000"
    assert "Category: Animals > Horses" in ex.text


def test_remove_overlap_is_case_and_punctuation_insensitive():
    train = [Example("Cotton T-Shirt, knitted", "6109100012", "cross"), Example("Steel pipe fitting", "7307199060", "cross")]
    held = [Example("cotton t shirt knitted", "6109100012", "cross")]
    assert [e.code for e in remove_overlap(train, held)] == ["7307199060"]


def test_tfidf_knn_ranks_similar_product_first():
    train = [
        Example("knitted cotton t-shirt for men", "6109100012", "cross"),
        Example("knitted cotton t-shirt for women", "6109100040", "cross"),
        Example("cast carbon steel pipe fitting with flanges", "7307199060", "cross"),
        Example("forged steel pipe flange", "7307913000", "cross"),
    ]
    model = TfidfKnn(k=3).fit(train)
    preds = model.predict(["steel pipe fitting, cast, flanged"])
    assert preds[0][0].startswith("7307")
    assert all(p.startswith("7307") for p in preds[0])


def _bag_of_words_encoder(vocab):
    """A stand-in for a sentence-embedding model: counts of a few words."""

    def encode(texts):
        return np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype=float)

    return encode


def test_embedding_knn_with_fake_encoder():
    train = [
        Example("knitted cotton t-shirt", "6109100012", "cross"),
        Example("cotton t-shirt knitted for women", "6109100040", "cross"),
        Example("steel pipe fitting", "7307199060", "cross"),
    ]
    enc = _bag_of_words_encoder(["cotton", "shirt", "steel", "pipe"])
    model = EmbeddingKnn(enc, k=2).fit(train)
    preds = model.predict(["pipe made of steel", "cotton shirt"])
    assert preds[0][0] == "7307199060"
    assert preds[1][0].startswith("6109")


def test_vote_weights_by_similarity_and_skips_non_positive():
    sims = np.array([[0.9, 0.2, 0.3, -0.5]])
    codes = ["A", "B", "B", "C"]
    assert vote(sims, codes, k=4, top_n=5) == [["A", "B"]]  # A=0.9 beats B=0.5; C never votes
    assert vote(sims, codes, k=1, top_n=5) == [["A"]]
