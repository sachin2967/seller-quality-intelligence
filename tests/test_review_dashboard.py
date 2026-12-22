from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


def test_dashboard_applies_budget_to_selected_cutoff(monkeypatch):
    rows = [("2018-02-01", "different-cohort", 1.0)]
    rows.extend(("2018-01-01", f"seller-{i:03}", 0.5) for i in range(150, 0, -1))
    frame = pd.DataFrame(rows, columns=["cutoff", "seller_id", "score"])
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: frame)

    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app/app.py"
    app = AppTest.from_file(entrypoint, default_timeout=30).run()
    assert not app.exception
    assert app.dataframe[0].value["Seller"].tolist() == ["different-cohort"]

    app.selectbox[0].set_value("2018-01-01").run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table["Seller"].tolist() == [f"seller-{i:03}" for i in range(1, 101)]
    assert table["Rank"].tolist() == list(range(1, 101))
    assert table["Percentile"].iloc[0] == 100.0
    assert table["Percentile"].iloc[-1] == round(100 * (1 - 99 / 150), 1)

    app.selectbox[1].set_value(200).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 150
