"""
tests/test_api.py

Integration tests for the FastAPI clinical spirometry API (Phase 3.3):
- `GET /api/models/status`
- `POST /api/analyze` for both `captive` and `beached` regimes
- `GET /api/export/{session_id}`
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


def _synthetic_spirometry_csv(
    *,
    animal: str = "TestDolphin",
    sex: str = "F",
    body_mass: float = 180.0,
    n_breaths: int = 2,
    hz: float = 200.0,
) -> bytes:
    """Build a compact raw Time/flow CSV covering `n_breaths` clean respiratory cycles."""
    dt = 1.0 / hz
    frames: list[pd.DataFrame] = []
    for b_idx in range(n_breaths):
        t0 = 2.0 + b_idx * 3.5
        t = np.arange(0.0, 1.2, dt) + t0
        flow = np.zeros_like(t)
        m_exp = (t >= t0) & (t < t0 + 0.40)
        flow[m_exp] = -22.0 * np.sin(np.pi * (t[m_exp] - t0) / 0.40)
        m_ins = (t >= t0 + 0.40) & (t < t0 + 1.00)
        flow[m_ins] = 16.0 * np.sin(np.pi * (t[m_ins] - (t0 + 0.40)) / 0.60)
        frames.append(
            pd.DataFrame(
                {
                    "Time": t,
                    "flow": flow,
                    "Animal": animal,
                    "Sex": sex,
                    "Body mass": body_mass,
                    "File": f"{animal.lower()}_session.txt",
                }
            )
        )
    buf = BytesIO()
    pd.concat(frames, ignore_index=True).to_csv(buf, index=False)
    return buf.getvalue()


def test_get_models_status(client: TestClient) -> None:
    res = client.get("/api/models/status")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in {"ok", "degraded"}
    assert "models" in body
    assert body["models"]["captive"]["regime"] == "captive"
    assert body["models"]["beached"]["regime"] == "beached"
    assert isinstance(body["models"]["captive"]["loaded"], bool)
    assert isinstance(body["models"]["beached"]["loaded"], bool)
    assert body["all_loaded"] is (
        body["models"]["captive"]["loaded"] and body["models"]["beached"]["loaded"]
    )


@pytest.mark.parametrize("regime", ["captive", "beached"])
def test_post_analyze_and_export(client: TestClient, regime: str) -> None:
    csv_bytes = _synthetic_spirometry_csv()
    res = client.post(
        "/api/analyze",
        files={"file": ("synthetic_spirometry.csv", csv_bytes, "text/csv")},
        data={"regime": regime},
    )
    assert res.status_code == 200, res.text
    payload = res.json()

    assert payload["regime"] == regime
    assert payload["session_id"]
    assert payload["filename"] == "synthetic_spirometry.csv"
    assert payload["export_url"] == f"/api/export/{payload['session_id']}"

    kpi = payload["kpi_summary"]
    assert kpi["regime"] == regime
    assert kpi["total_animals"] >= 1
    assert kpi["total_sessions"] >= 1
    assert kpi["total_breaths"] >= 1
    assert len(payload["session_records"]) == kpi["total_sessions"]
    assert len(payload["animal_records"]) == kpi["total_animals"]
    assert len(payload["breath_records"]) == kpi["total_breaths"]
    assert "Mixed_Sessions" in payload["animal_records"][0]

    breath0 = payload["breath_records"][0]
    assert "Predicted_Health" in breath0
    assert "submodel" in breath0
    assert "quality_flag" in breath0
    if regime == "beached":
        assert "Fahlman_2025_Prob_Sick" in breath0
        assert breath0["submodel"] in {
            "primary_mass_normalized",
            "fallback_base_88",
        }

    assert isinstance(payload["curves"], list)
    if payload["curves"]:
        curve0 = payload["curves"][0]
        assert curve0["n_points"] <= 400
        assert len(curve0["flow_time"]["t_s"]) == curve0["n_points"]
        assert len(curve0["volume_time"]["volume_l"]) == curve0["n_points"]
        assert len(curve0["flow_volume_loop"]["flow_ls"]) == curve0["n_points"]
        assert "landmarks" in curve0

    export = client.get(f"/api/export/{payload['session_id']}")
    assert export.status_code == 200
    assert (
        export.headers["content-type"]
        == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert "attachment" in export.headers.get("content-disposition", "").lower()
    assert export.content[:2] == b"PK"  # ZIP/XLSX magic bytes

    xl = pd.ExcelFile(BytesIO(export.content))
    required_sheets = {
        "Summary_KPI",
        "Diagnoses_By_Animal",
        "Diagnoses_By_Session",
        "Diagnoses_By_Breath",
    }
    assert required_sheets.issubset(set(xl.sheet_names))


def test_export_unknown_session_returns_404(client: TestClient) -> None:
    res = client.get("/api/export/nonexistent_session_id_000")
    assert res.status_code == 404


def test_analyze_rejects_unsupported_extension(client: TestClient) -> None:
    res = client.post(
        "/api/analyze",
        files={"file": ("notes.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"regime": "captive"},
    )
    assert res.status_code == 400
