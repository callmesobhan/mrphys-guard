"""Offline unit tests for mrphys-guard MedGemma 2 IFU extractor, hard safety gate, sCT visual triage, and MCP driver."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mrphys_guard.implant_safety_csp import verify_implant_safety_csp
from mrphys_guard.ir import (
    AbstentionCode,
    AbstentionError,
    MRSafetyLabel,
    MRSequenceSpec,
    ScannerFieldSpec,
)
from mrphys_guard.medgemma_adapter import (
    OllamaMedGemmaClient,
    audit_sct_slice_with_medgemma,
    extract_implant_spec_with_medgemma,
    run_medgemma_mcp_session,
)


def test_medgemma_ifu_extractor_converts_gauss_and_feeds_formal_csp() -> None:
    ifu = (
        "ACME NeuroStim Pro DBS System: MR Conditional at 1.5 T horizontal closed-bore only. "
        "Maximum spatial field gradient 1900 gauss/cm. Maximum B1+rms <= 1.1 uT, Head SAR <= 0.4 W/kg, "
        "whole-body SAR <= 0.5 W/kg, slew rate <= 125 T/m/s, max active scan time 30 min."
    )

    def fake_chat(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "device_id": "acme_neurostim_dbs",
                        "device_name": "ACME NeuroStim Pro DBS System",
                        "category": "neurostimulator",
                        "mr_status": "MR_CONDITIONAL",
                        "allowed_b0_T": [1.5],
                        "max_spatial_gradient_T_per_m": 1900.0,  # test defensive G/cm -> T/m guard!
                        "max_b1_rms_uT": 1.1,
                        "max_wb_sar_W_per_kg": 0.5,
                        "max_head_sar_W_per_kg": 0.4,
                        "max_slew_rate_T_per_m_s": 125.0,
                        "max_db_dt_T_per_s": None,
                        "max_active_scan_time_min": 30.0,
                        "allowed_rf_coils": ["tx_rx_head_only", "whole_body_circularly_polarized"],
                        "requires_isocenter_exclusion": False,
                    }
                )
            }
        }

    spec = extract_implant_spec_with_medgemma(ifu, client=OllamaMedGemmaClient(chat_fn=fake_chat))
    assert spec.mr_status is MRSafetyLabel.MR_CONDITIONAL
    assert spec.max_spatial_gradient_T_per_m == pytest.approx(19.0)
    assert spec.max_b1_rms_uT == pytest.approx(1.1)

    scanner = ScannerFieldSpec(b0_T=1.5, max_spatial_gradient_T_per_m=18.0)
    high_sar_seq = MRSequenceSpec(
        name="HighSAR_bSSFP",
        sequence_type="bSSFP",
        b0_T=1.5,
        bandwidth_hz_per_px=600.0,
        flip_angle_deg=55.0,
        tr_ms=4.5,
        te_ms=2.25,
        rf_pulse_duration_ms=0.7,
        anatomy="head",
    )
    verdict = verify_implant_safety_csp(scanner, [high_sar_seq], spec)
    assert verdict.verdict == "VIOLATION"
    assert any("b1" in v.lower() or "sar" in v.lower() for v in verdict.violated_constraints)


def test_medgemma_ifu_extractor_enforces_hard_abstention_on_unsafe_and_unspecified() -> None:
    def unsafe_chat(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "device_id": "old_clip",
                        "device_name": "Ferromagnetic Cerebral Aneurysm Clip",
                        "category": "aneurysm_clip",
                        "mr_status": "MR_UNSAFE",
                    }
                )
            }
        }

    with pytest.raises(AbstentionError) as exc1:
        extract_implant_spec_with_medgemma(
            "Ferromagnetic aneurysm clip — MR UNSAFE, strictly contraindicated.",
            client=OllamaMedGemmaClient(chat_fn=unsafe_chat),
        )
    assert exc1.value.code is AbstentionCode.MR_UNSAFE_DEVICE_DETECTED

    def vague_chat(_m: Any, _t: Any) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "device_id": "unknown_stent",
                        "device_name": "Unlabeled Stent",
                        "category": "stent",
                        "mr_status": "MR_CONDITIONAL",  # claims conditional with NO limits -> forced UNSPECIFIED!
                    }
                )
            }
        }

    with pytest.raises(AbstentionError) as exc2:
        extract_implant_spec_with_medgemma(
            "Patient has an unknown stent placed in 2012, no records.",
            client=OllamaMedGemmaClient(chat_fn=vague_chat),
        )
    assert exc2.value.code is AbstentionCode.UNSPECIFIED_IMPLANT_CONDITION


def test_sct_visual_triage_and_mcp_driver(tmp_path: Path) -> None:
    png = tmp_path / "sct_slice.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    def fake_vis(messages: list[dict[str, Any]], _t: Any) -> dict[str, Any]:
        assert "images" in messages[-1]
        return {
            "message": {
                "content": json.dumps(
                    {
                        "suspected_bone_to_air_swap": True,
                        "suspected_missing_metal": False,
                        "suspected_air_cavity_ere_risk": True,
                        "recommended_action": "HOLD",
                        "summary": "Cortical bone dropout and rectal gas pocket detected.",
                    }
                )
            }
        }

    tri = audit_sct_slice_with_medgemma(png, client=OllamaMedGemmaClient(chat_fn=fake_vis))
    assert tri.suspected_bone_to_air_swap is True
    assert tri.recommended_action == "HOLD"

    step = {"n": 0}

    def fake_mcp(messages: list[dict[str, Any]], tools: Any) -> dict[str, Any]:
        assert tools and len(tools) >= 9
        step["n"] += 1
        if step["n"] == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "mrphys_lookup_implant_profile", "arguments": {"implant_id": "generic_dbs_lead_1p5t"}}}
                    ],
                }
            }
        return {"message": {"role": "assistant", "content": f"Looked up profile: {messages[-1]['content'][:80]}"}}

    trace = run_medgemma_mcp_session("Look up DBS 1.5T implant profile.", client=OllamaMedGemmaClient(chat_fn=fake_mcp))
    assert len(trace.tool_calls) == 1
    assert trace.tool_calls[0]["is_error"] is False
