"""Tests for step 1.1 (src/clean.py), using two tiny hand-made CSVs, not the real data."""
from src.clean import build_clean_table

HEADER = (",trans_date_trans_time,cc_num,merchant,category,amt,first,last,gender,street,city,"
          "state,zip,lat,long,city_pop,job,dob,trans_num,unix_time,merch_lat,merch_long,is_fraud\n")


def row(idx, ts, merchant, trans_num, is_fraud=0):
    return (f'{idx},{ts},111,"{merchant}",grocery_pos,10.5,Ann,Lee,F,1 Main St,Town,NC,12345,'
            f"36.0,-81.0,1000,Teacher,1990-01-01,{trans_num},1325376018,36.1,-81.1,{is_fraud}\n")


def make_files(tmp_path):
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    # Train rows are written out of time order on purpose, to test sorting.
    train.write_text(HEADER
                     + row(0, "2019-01-02 10:00:00", "fraud_Kub and Mann", "b")
                     + row(1, "2019-01-01 09:00:00", "fraud_Rippin, Kub", "a", is_fraud=1))
    test.write_text(HEADER + row(0, "2020-07-01 08:00:00", "fraud_Heller", "c"))
    return build_clean_table(train, test).df()


def test_keeps_every_row(tmp_path):
    assert len(make_files(tmp_path)) == 3


def test_strips_fraud_prefix_only_at_start(tmp_path):
    df = make_files(tmp_path)
    assert list(df["merchant"]) == ["Rippin, Kub", "Kub and Mann", "Heller"]
    assert not df["merchant"].str.startswith("fraud_").any()


def test_sorted_by_time_across_both_files(tmp_path):
    df = make_files(tmp_path)
    assert df["ts"].is_monotonic_increasing
    assert list(df["trans_num"]) == ["a", "b", "c"]


def test_source_marks_the_file(tmp_path):
    assert list(make_files(tmp_path)["source"]) == ["train", "train", "test"]


def test_drops_index_and_unix_time(tmp_path):
    cols = set(make_files(tmp_path).columns)
    assert "unix_time" not in cols
    assert "column00" not in cols and "" not in cols
    assert {"ts", "cc_num", "merchant", "amt", "is_fraud"} <= cols


def test_label_preserved(tmp_path):
    df = make_files(tmp_path)
    assert df.set_index("trans_num")["is_fraud"].to_dict() == {"a": 1, "b": 0, "c": 0}
