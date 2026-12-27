"""Per-sense examples: attaching them and choosing what to generate."""
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gemini_fill  # noqa: E402
import sense_examples  # noqa: E402


def row(groups):
    return ("spa", "banco", None, None, "noun", json.dumps(groups), 0, "banco")


def test_attach():
    store = {("banco", ""): {None: [{"t": "A", "tr": "a"}],
                             "bench": [{"t": "B", "tr": "b"}]}}
    first, second = sense_examples.attach(
        [row([{"g": ["bank"]}, {"g": ["bench"]}]), row([{"g": ["shoal"]}])], store)
    groups = json.loads(first[5])
    assert [g["x"][0]["t"] for g in groups] == ["A", "B"]
    assert "x" not in json.loads(second[5])[0]


def test_generate_per_sense():
    import sqlite3
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        con = sqlite3.connect(d / "spa.db")
        con.execute("CREATE TABLE entries (source, headword, alt_headword, reading, "
                    "part_of_speech, meaning, is_common, reading_latin, freq_rank)")
        con.execute("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?)",
                    (*row([{"g": ["bank"]}, {"g": ["bench"]}]), 1))
        con.commit()
        con.close()
        args = Namespace(lang="es", dictionary=d / "spa.db", store=d / "g.jsonl",
                         state=d / "s.json", max_requests=1, batch_size=5, sleep=0)
        items = [{"index": i, "sentence": f"El banco numero {n} es muy bonito.",
                  "surface": "banco", "translation": "The bank is nice."}
                 for i in (1, 2) for n in ("uno", "dos")]
        assert gemini_fill.run(args, lambda p: (items, "fake"))["accepted"] == 4
        stored = sense_examples.load(args.store)[("banco", "")]
        assert sorted(stored) == ["bank", "bench"]
        assert gemini_fill.pick_candidates(
            gemini_fill.LANGS["es"], args.dictionary, {("banco", ""): stored}, {}, 9) == []


if __name__ == "__main__":
    test_attach()
    test_generate_per_sense()
    print("ok")
