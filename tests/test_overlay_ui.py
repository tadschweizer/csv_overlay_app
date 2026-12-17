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


def test_static_friction_keeps_results_without_breakaway_bar(monkeypatch):
    import advpb.export as export

    upload = BytesIO(synthetic_sf().encode())
    upload.name = "Synthetic ln 100 S#1 SF.csv"
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: [upload])
    original_export = export.to_html
    exported_titles = []

    def record_export(tables, figs):
        assert not tables["SF Breakaway"].empty
        exported_titles.extend(fig.layout.title.text for fig in figs)
        return original_export(tables, figs)

    monkeypatch.setattr(export, "to_html", record_export)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    assert not app.exception
    sf_tab = next(tab for tab in app.tabs if tab.label == "Static Friction")
    assert not sf_tab.dataframe[0].value.empty
    assert not sf_tab.get("plotly_chart")
    chart_titles = [json.loads(chart.proto.spec)["layout"]["title"]["text"] for chart in app.get("plotly_chart")]
    assert "SF Force vs Position" in chart_titles
    assert "SF Force vs Position" in exported_titles
    assert not any("Breakaway" in (title or "") for title in exported_titles)

def test_durability_uses_unique_csv_filenames_in_picker_chart_and_report(monkeypatch):
    import advpb.export as export

    names = [
        "Batch A water ln 100 S#1 DUR.csv",
        "Batch A saline ln 100 S#1 DUR.csv",
        "No lot recorded DUR.csv",
    ]
    uploads = []
    for name, csv in [(n, synthetic_dur()) for n in names] + [("Unrelated SF.csv", synthetic_sf())]:
        upload = BytesIO(csv.encode())
        upload.name = name
        uploads.append(upload)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploads)

    original_export = export.to_html
    report_names = []

    def record_export(tables, figs):
        chart = next(fig for fig in figs if fig.layout.title.text == "DUR Max Push / Pull per Cycle")
        report_names[:] = [trace.name for trace in chart.data]
        return original_export(tables, figs)

    monkeypatch.setattr(export, "to_html", record_export)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()

    def chart_traces():
        assert not app.exception
        dur_tab = next(tab for tab in app.tabs if tab.label == "Durability")
        chart = json.loads(dur_tab.get("plotly_chart")[0].proto.spec)
        return chart["data"]

    traces = chart_traces()
    picker = next(widget for widget in app.multiselect if widget.label == "Files to plot")
    assert picker.options == names
    assert picker.value == names
    expected = [f"{n} {direction}" for n in names for direction in ("push", "pull")]
    assert report_names == [trace["name"] for trace in traces] == expected
    assert all("%{fullData.name}" in trace["hovertemplate"] for trace in traces)

    picker.set_value([names[1]]).run()
    assert [trace["name"] for trace in chart_traces()] == expected[2:4]
