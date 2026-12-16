from io import BytesIO
import json
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

from test_analysis import _write, synthetic_dur, synthetic_sf


def test_overlay_selects_only_active_group_and_resets_on_switch(monkeypatch):
    sf1 = "Synthetic ln 100 S#1 SF.csv"
    sf2 = "Synthetic ln 100 S#2 SF.csv"
    lub = "Synthetic ln 200 S#3 LUB.csv"
    dur = "Synthetic ln 300 S#4 DUR.csv"
    lub_csv = _write(
        [(0, 2, 1, 1), (0.5, 2.5, 1, 1), (1, 3, 1, 1), (0.5, -1, 1, 2), (0, -2, 1, 2)],
        "Synthetic Lubricity",
        [(1, 30, 1, 0), (2, 30, -1, 0)],
    )
    uploads = []
    for name, csv in [
        (sf1, synthetic_sf()), (sf2, synthetic_sf()), (lub, lub_csv), (dur, synthetic_dur())
    ]:
        upload = BytesIO(csv.encode())
        upload.name = name
        uploads.append(upload)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploads)

    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()

    def check(group, selected):
        assert not app.exception
        picker = next(widget for widget in app.multiselect if widget.label == "Files")
        assert picker.value == selected
        charts = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        chart = next(c for c in charts if c["layout"]["title"]["text"] == f"{group} Force vs Position")
        assert {trace["legendgroup"] for trace in chart["data"]} == set(selected)
        return picker

    app.radio[0].set_value("LUB").run()
    check("LUB", [lub])
    app.radio[0].set_value("SF").run()
    check("SF", [sf1, sf2]).set_value([sf2]).run()
    check("SF", [sf2])
    app.run()
    check("SF", [sf2])
    app.radio[0].set_value("DUR").run()
    check("DUR", [dur])
    app.radio[0].set_value("SF").run()
    check("SF", [sf1, sf2])

    # Replacing the upload batch must not leave any stale file ids selected.
    uploads[:] = [upload for upload in uploads if upload.name != sf1]
    app.run()
    check("SF", [sf2])
    check("SF", [sf2]).set_value([]).run()
    check("SF", [])
    previous_uploads = uploads[:]
    uploads.clear()
    app.run()
    assert not app.exception
    uploads.extend(previous_uploads)
    app.run()
    app.radio[0].set_value("SF").run()
    check("SF", [sf2])
