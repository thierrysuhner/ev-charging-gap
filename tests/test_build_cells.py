import zipfile

import pandas as pd
import pytest

import scripts.build_cells as bc


def _zip(path, member: str, frame: pd.DataFrame):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(member, frame.to_csv(index=False))
    return path


@pytest.fixture
def sfoe_files(tmp_path, monkeypatch):
    """Tiny SFOE charging-demand files: Val de Bagnes (6037) merged from 6031 and 6036, plus one unmapped number."""
    def write(vehicles: pd.DataFrame, shares: pd.DataFrame) -> None:
        monkeypatch.setattr(bc, "VEHICLES_ZIP", _zip(tmp_path / "veh.zip", "Fahrzeugbestand_PW_Gemeinden.csv", vehicles))
        monkeypatch.setattr(bc, "AVAILABILITY_ZIP", _zip(tmp_path / "avail.zip", "Anteil_BEV_kein_Heim_Gemeinden.csv",
                                                         shares))
    return write


def _vehicles(rows):
    return pd.DataFrame([{"Region_ID": r, "Jahr": bc.YEAR, "Antrieb": a, "Anzahl_Fahrzeugbestand_Personenwagen": n}
                         for r, a, n in rows])


def _shares(rows):
    return pd.DataFrame([{"Region_ID": r, "Jahr": bc.YEAR, "Ladewelt": w, "Anteil_kein_Heim": s}
                         for r, w, s in rows])


def test_predecessors_add_stock_and_weight_shares_by_bev(sfoe_files):
    sfoe_files(
        _vehicles([(6031, "BEV", 60), (6036, "BEV", 40), (6031, "PHEV", 5), (6036, "PHEV", 7), (999, "BEV", 3)]),
        _shares([(6031, "Bequem", 0.1), (6036, "Bequem", 0.3), (6031, "Flexibel", 0.2), (6036, "Flexibel", 0.4),
                 (6031, "Geplant", 0.3), (6036, "Geplant", 0.5),
                 (999, "Bequem", 0.2), (999, "Flexibel", 0.2), (999, "Geplant", 0.2)]),
    )
    out, diag = bc.sfoe_municipal_values({6037})
    row = out.set_index("bfs_nummer").loc[6037]
    assert row["ev_bev"] == 100 and row["ev_phev"] == 12
    assert row["share_no_home_charging"] == pytest.approx(0.28)  # Flexibel, BEV-weighted
    assert row["share_no_home_charging_min"] == pytest.approx(0.18)
    assert row["share_no_home_charging_max"] == pytest.approx(0.38)
    assert row["share_no_home_charging_mean"] == pytest.approx(0.28)
    assert diag["unmapped_region_ids"] == [999] and diag["unmapped_bev"] == 3


def test_missing_share_for_bev_stock_is_an_error_not_zero(sfoe_files):
    sfoe_files(_vehicles([(6031, "BEV", 60), (6036, "BEV", 40), (6031, "PHEV", 1)]),
               _shares([(6031, "Bequem", 0.1), (6031, "Flexibel", 0.2), (6031, "Geplant", 0.3),
                        (6036, "Bequem", 0.3), (6036, "Geplant", 0.5)]))  # 6036 has no Flexibel share
    with pytest.raises(ValueError, match="no-home shares missing"):
        bc.sfoe_municipal_values({6037})
