"""Exercise Streamlit's actual entry point without a browser or network."""
from pathlib import Path
from importlib.util import find_spec
from streamlit.testing.v1 import AppTest

def test_streamlit_pair_and_custom_graph():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=60).run()
    assert not app.exception
    assert "MindGraph" in app.title[0].value
    assert len(app.metric)>=4
    expected = ["Character TF-IDF", "Exact normalized labels"]
    if find_spec("sentence_transformers") is not None:
        expected.append("Sentence-BERT (optional)")
    assert app.sidebar.selectbox[0].options == expected
    app.sidebar.selectbox[0].select("exact").run()
    assert not app.exception
    app.radio[0].set_value("Custom graph JSON").run()
    assert not app.exception
    app.text_area[0].set_value("{invalid").run()
    assert not app.exception
    assert "Invalid graph" in app.error[0].value
