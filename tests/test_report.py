import numpy as np
import pytest

from pikapika.cli import main
from pikapika.io.inputfile import parse_input
from pikapika.models.cpmg import meiboom
from pikapika.report.curves import series_of
from pikapika.schemas.fit import FitResult


def _input():
    lines = ["FUNCTION CPMG_MEIBOOM", "GPAR KEX 100 5000 10 1500", "SET 5-HN", "PAR KEX KEX",
             "PAR PDW 1e3 1e6 10 2e5", "PAR R20_0 5 20 10 10", "PAR R20_1 5 20 10 12"]
    for index, ratio, r20 in (("0", 1.0, 10.0), ("1", 1.4, 12.0)):
        for inv_tcp in (2000.0, 100.0, 400.0, 400.0, 800.0):
            y = float(meiboom(inv_tcp, ratio, 1500.0, 2e5, r20))
            lines.append(f"DATA {inv_tcp} {ratio} {index} {y:.8f} 0.2")
    return ("\n".join(lines) + "\n").encode()


def _result():
    params = {"KEX": 1500.0, "PDW": 2e5, "R20_0": 10.0, "R20_1": 12.0}
    return FitResult(function="CPMG_MEIBOOM", seed=0, chi2=0.0, n_points=10, n_free=4, clusters=[],
                     sets={"5-HN": {"params": params, "chi2": 0.0, "n_points": 10}})


def test_series_follow_the_fields_and_the_curve_goes_through_the_data():
    series = series_of(parse_input(_input()), _result(), "5-HN")
    assert [s.label for s in series] == ["field x1", "field x1.4"]
    for s in series:
        assert list(s.x) == [50.0, 200.0, 200.0, 400.0, 1000.0]  # nu_CPMG, sorted, replicates kept
        np.testing.assert_allclose(s.residual, 0.0, atol=1e-6)
        np.testing.assert_allclose(np.interp(s.x, s.curve_x, s.curve_y), s.y, atol=0.05)


def test_command_line_writes_plots_and_table(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    source = tmp_path / "pika.in"
    source.write_bytes(_input())
    main(["fit", str(source), "--starts", "3", "--json", str(tmp_path / "r.json"),
          "--csv", str(tmp_path / "r.csv"), "--plots", str(tmp_path / "r.pdf")])
    assert (tmp_path / "r.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "r.csv").read_text().startswith("set,chi2,n_points,KEX,PDW,R20_0,R20_1")
    main(["plot", str(source), str(tmp_path / "r.json"), "-o", str(tmp_path / "again.png")])
    assert (tmp_path / "again.png").read_bytes().startswith(b"\x89PNG")


def test_publication_figures_share_one_y_range(tmp_path):
    pytest.importorskip("matplotlib")
    from pikapika.report.plots import _publication_pages, save_plots

    doc, result = parse_input(_input()), _result()
    axes = next(_publication_pages(doc, result)).axes
    assert len(axes) == 1  # no residual panel
    assert axes[0].get_title(loc="left") == "5-HN" and "R_2" in axes[0].get_ylabel()
    assert axes[0].get_ylim()[0] == 0.0
    assert [line.get_color() for line in axes[0].lines if len(line.get_xdata()) == 200] == ["black", "blue"]
    assert next(_publication_pages(doc, result, (5.0, 40.0))).axes[0].get_ylim() == (5.0, 40.0)
    save_plots(doc, result, tmp_path / "f.pdf", style="publication", ylim=(0, 60))
    assert (tmp_path / "f.pdf").read_bytes().startswith(b"%PDF")
    with pytest.raises(ValueError, match="lower limit"):
        save_plots(doc, result, tmp_path / "g.pdf", style="publication", ylim=(60, 0))
    with pytest.raises(ValueError, match="publication figures only"):
        save_plots(doc, result, tmp_path / "g.pdf", ylim=(0, 60))


def test_command_line_writes_publication_figures(tmp_path):
    pytest.importorskip("matplotlib")
    source = tmp_path / "pika.in"
    source.write_bytes(_input())
    main(["fit", str(source), "--starts", "3", "--json", str(tmp_path / "r.json"),
          "--figures", str(tmp_path / "f.pdf"), "--ylim", "0", "50"])
    main(["plot", str(source), str(tmp_path / "r.json"), "-o", str(tmp_path / "f.png"), "--publication"])
    assert (tmp_path / "f.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "f.png").read_bytes().startswith(b"\x89PNG")
