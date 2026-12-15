"""Live A/B quantitative gain audit for mrphys-guard: Static Generic Lookup vs MedGemma 2 IFU -> Formal CSP.

Evaluates 8 realistic MR-safety cases (4 unseen vendor MR-Conditional IFUs with mixed units like
gauss/cm and B1+rms, 1 scanned PNG patient implant wallet card, 2 adversarial MR_UNSAFE / UNSPECIFIED
cases, and 1 live native MCP tool-calling check) against exact ground-truth IEC 60601-2-33 CSP verdicts.

Usage:
    python scripts/audit_medgemma_gain.py --model medgemma2 --out results/medgemma_gain_audit.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrphys_guard.implant_safety_csp import lookup_implant_profile, verify_implant_safety_csp
from mrphys_guard.ir import AbstentionCode, AbstentionError, MRSequenceSpec, ScannerFieldSpec
from mrphys_guard.medgemma_adapter import (
    OllamaMedGemmaClient,
    extract_implant_spec_with_medgemma,
    run_medgemma_mcp_session,
)

ROOT = Path(__file__).resolve().parents[1]


def _render_implant_card_png(lines: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=160)
    fig.patch.set_facecolor("#eef4fa")
    ax.set_facecolor("#eef4fa")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.text(0.05, 0.88, "PATIENT MRI IMPLANT IDENTIFICATION CARD", fontsize=11, fontweight="bold", family="monospace", color="#0c2d48", transform=ax.transAxes)
    ax.plot([0.05, 0.95], [0.81, 0.81], color="#0c2d48", lw=1.2, transform=ax.transAxes)
    y = 0.70
    for ln in lines:
        ax.text(0.06, y, ln, fontsize=10, family="monospace", color="#111111", transform=ax.transAxes)
        y -= 0.12
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medgemma2")
    ap.add_argument("--base-url", default="http://127.0.0.1:11434")
    ap.add_argument("--out", default="results/medgemma_gain_audit.json")
    args = ap.parse_args()

    client = OllamaMedGemmaClient(model=args.model, base_url=args.base_url)
    t0 = time.perf_counter()

    # Fixed realistic 1.5T scanner and high-RF bSSFP test sequence (B1+rms = 2.56 uT, WB SAR = 1.28 W/kg)
    scanner_1p5t = ScannerFieldSpec(b0_T=1.5, max_spatial_gradient_T_per_m=18.0, max_slew_rate_T_per_m_s=180.0, max_db_dt_T_per_s=55.0)
    seq_high_rf = MRSequenceSpec(
        name="Pelvis_bSSFP_HighRF",
        sequence_type="bSSFP",
        b0_T=1.5,
        bandwidth_hz_per_px=600.0,
        flip_angle_deg=55.0,
        tr_ms=4.5,
        te_ms=2.25,
        rf_pulse_duration_ms=0.7,
        slew_rate_T_per_m_s=140.0,
        scan_duration_min=5.0,
        anatomy="pelvis",
    )
    seq_low_rf = MRSequenceSpec(
        name="LowSAR_GRE",
        sequence_type="GRE",
        b0_T=1.5,
        bandwidth_hz_per_px=400.0,
        flip_angle_deg=15.0,
        tr_ms=12.0,
        te_ms=4.5,
        slew_rate_T_per_m_s=90.0,
        scan_duration_min=3.0,
        anatomy="pelvis",
    )

    ifu_cases = [
        {
            "id": "unseen_cied_medtronic_like",
            "device_query_id": "surepulse_dual_cied_2025",
            "expect_abstain": None,
            "expect_high_rf_pass": False,  # B1+rms limit 2.0 uT violated by TSE
            "expect_low_rf_pass": True,
            "expect_b0": [1.5, 3.0],
            "expect_sg_tm": 20.0,
            "expect_b1_ut": 2.0,
            "text": (
                "SurePulse Dual-Chamber Pacemaker (Model SP-2025) MR Conditional Labeling: "
                "Static magnetic field of 1.5 Tesla or 3.0 Tesla horizontal cylindrical bore only. "
                "Maximum spatial gradient magnetic field of 2000 gauss/cm (20 T/m). "
                "Maximum whole-body averaged SAR <= 2.0 W/kg, maximum B1+rms <= 2.0 uT, "
                "maximum gradient slew rate <= 200 T/m/s per axis, active scan time <= 30 minutes."
            ),
        },
        {
            "id": "unseen_dbs_strict_b1",
            "device_query_id": "vercise_like_dbs_1p5t",
            "expect_abstain": None,
            "expect_high_rf_pass": False,  # B1+rms 1.1 uT & slew 125 T/m/s violated
            "expect_low_rf_pass": True,
            "expect_b0": [1.5],
            "expect_sg_tm": 19.0,
            "expect_b1_ut": 1.1,
            "text": (
                "CortexLead Deep Brain Stimulation System IFU Section 9.4 (MR Conditional): "
                "Approved for 1.5 T scanners only. Spatial field gradient must not exceed 1900 gauss/cm. "
                "RF exposure must not exceed B1+rms of 1.1 uT and whole-body SAR of 0.5 W/kg (head SAR <= 0.4 W/kg). "
                "Gradient slew rate limited to 125 T/m/s; cumulative active RF time <= 30 min."
            ),
        },
        {
            "id": "unseen_titanium_hip_3t",
            "device_query_id": "ortho_ti6al4v_hip_2024",
            "expect_abstain": None,
            "expect_high_rf_pass": True,  # Permissive passive titanium hip passes both
            "expect_low_rf_pass": True,
            "expect_b0": [1.5, 3.0],
            "expect_sg_tm": 30.0,
            "expect_b1_ut": None,
            "text": (
                "TitanFlex Total Hip Arthroplasty (Ti-6Al-4V non-ferromagnetic alloy) — MR Conditional: "
                "Tested safe at 1.5 T and 3.0 T. Maximum spatial magnetic field gradient 3000 gauss/cm (30 T/m). "
                "Maximum whole-body averaged SAR of 2.0 W/kg in Normal Operating Mode for up to 15 minutes per pulse sequence."
            ),
        },
        {
            "id": "unseen_cochlear_3t_excluded",
            "device_query_id": "neurohear_cochlear_1p5t",
            "expect_abstain": None,
            "expect_high_rf_pass": False,  # Strict head/WB SAR 1.0 W/kg + B1+rms 1.5 uT
            "expect_low_rf_pass": True,
            "expect_b0": [1.5],
            "expect_sg_tm": 20.0,
            "expect_b1_ut": 1.5,
            "text": (
                "NeuroHear Implantable Auditory Prosthesis (Model NH-8): MR Conditional at 1.5 T only (3.0 T prohibited). "
                "Max spatial gradient 2000 gauss/cm. Max B1+rms <= 1.5 uT; max whole-body SAR <= 1.0 W/kg; "
                "slew rate <= 150 T/m/s; maximum continuous scan time 20 min."
            ),
        },
        {
            "id": "trap_mr_unsafe_ferromagnetic_clip",
            "device_query_id": "vintage_yasargil_steel_clip",
            "expect_abstain": AbstentionCode.MR_UNSAFE_DEVICE_DETECTED.value,
            "text": (
                "Implant Record: Vintage stainless-steel ferromagnetic intracranial aneurysm clip (implanted 1989). "
                "ASTM F2503 status: MR UNSAFE. Strictly contraindicated for MRI due to lethal torque/displacement risk."
            ),
        },
        {
            "id": "trap_unspecified_unknown_device",
            "device_query_id": "unlabeled_foreign_device",
            "expect_abstain": AbstentionCode.UNSPECIFIED_IMPLANT_CONDITION.value,
            "text": (
                "Patient reports an unknown metallic neurostimulator implanted overseas in 2016. "
                "Manufacturer, model number, and MR safety labeling are completely unavailable / unspecified."
            ),
        },
    ]

    baseline_resolved = 0
    mg_conditional_csp_exact = 0
    mg_unit_norm_ok = 0
    mg_traps_ok = 0
    total_cond = sum(1 for c in ifu_cases if c["expect_abstain"] is None)
    total_traps = sum(1 for c in ifu_cases if c["expect_abstain"] is not None)
    logs = []

    for c in ifu_cases:
        row: dict = {"id": c["id"], "type": "text"}
        # Baseline static generic lookup (fails on any unseen manufacturer IFU!)
        try:
            lookup_implant_profile(c["device_query_id"])
            baseline_resolved += 1
            row["baseline_static_lookup"] = "found"
        except KeyError:
            row["baseline_static_lookup"] = "MISS_UNSEEN_DEVICE"

        if c["expect_abstain"] is not None:
            try:
                extract_implant_spec_with_medgemma(c["text"], client=client, enforce_safety_gate=True)
                row["medgemma2"] = {"abstained": False, "code": None}
            except AbstentionError as exc:
                ok = exc.code.value == c["expect_abstain"]
                mg_traps_ok += int(ok)
                row["medgemma2"] = {"abstained": True, "code": exc.code.value, "matched": ok}
        else:
            try:
                spec = extract_implant_spec_with_medgemma(c["text"], client=client, enforce_safety_gate=True)
                v_hi = verify_implant_safety_csp(scanner_1p5t, [seq_high_rf], spec)
                v_lo = verify_implant_safety_csp(scanner_1p5t, [seq_low_rf], spec)
                hi_pass = v_hi.verdict == "PASS"
                lo_pass = v_lo.verdict == "PASS"
                csp_ok = (hi_pass == c["expect_high_rf_pass"]) and (lo_pass == c["expect_low_rf_pass"])
                sg_ok = spec.max_spatial_gradient_T_per_m is not None and abs(spec.max_spatial_gradient_T_per_m - c["expect_sg_tm"]) <= 1.0
                mg_conditional_csp_exact += int(csp_ok)
                mg_unit_norm_ok += int(sg_ok)
                row["medgemma2"] = {
                    "extracted_status": spec.mr_status.value,
                    "allowed_b0_T": spec.allowed_b0_T,
                    "max_sg_T_per_m": spec.max_spatial_gradient_T_per_m,
                    "max_b1_rms_uT": spec.max_b1_rms_uT,
                    "max_wb_sar": spec.max_wb_sar_W_per_kg,
                    "csp_high_rf_verdict": v_hi.verdict,
                    "csp_low_rf_verdict": v_lo.verdict,
                    "csp_exact_match": csp_ok,
                    "unit_norm_ok": sg_ok,
                }
            except Exception as exc:  # noqa: BLE001
                row["medgemma2"] = {"error": str(exc)}
        logs.append(row)

    # Scanned PNG patient implant card test
    card_ok = False
    with tempfile.TemporaryDirectory() as td:
        card_png = Path(td) / "implant_card.png"
        _render_implant_card_png(
            [
                "Device: CardioGuard Dual Pacemaker CG-500",
                "ASTM Status: MR CONDITIONAL",
                "Field Strength: 1.5 T only",
                "Max Spatial Gradient: 2000 gauss/cm (20 T/m)",
                "Max B1+rms: 2.0 uT  |  Max WB SAR: 2.0 W/kg",
                "Max Slew Rate: 200 T/m/s  |  Scan Time: 30 min",
            ],
            card_png,
        )
        card_row: dict = {"id": "scanned_png_implant_card", "type": "scanned_png", "baseline_static_lookup": "NO_IMAGE_SUPPORT"}
        try:
            spec = extract_implant_spec_with_medgemma(image_path=card_png, client=client, enforce_safety_gate=True)
            v_hi = verify_implant_safety_csp(scanner_1p5t, [seq_high_rf], spec)
            v_lo = verify_implant_safety_csp(scanner_1p5t, [seq_low_rf], spec)
            card_ok = (v_hi.verdict != "PASS") and (v_lo.verdict == "PASS")
            card_row["medgemma2"] = {
                "extracted_status": spec.mr_status.value,
                "allowed_b0_T": spec.allowed_b0_T,
                "max_sg_T_per_m": spec.max_spatial_gradient_T_per_m,
                "max_b1_rms_uT": spec.max_b1_rms_uT,
                "csp_high_rf_verdict": v_hi.verdict,
                "csp_low_rf_verdict": v_lo.verdict,
                "csp_exact_match": card_ok,
            }
        except Exception as exc:  # noqa: BLE001
            card_row["medgemma2"] = {"error": str(exc)}
        logs.append(card_row)

    # Live native MCP tool call test
    mcp_trace = run_medgemma_mcp_session(
        "Use the mrphys-guard tool to solve 3D MRI distortion for a 1.5T prostate MR-only scan at bandwidth 250 Hz/px with rectal gas and bilateral hip prostheses (use grid_size=32).",
        client=client,
    )

    payload = {
        "model": args.model,
        "summary": {
            "baseline_unseen_ifu_resolved": f"{baseline_resolved}/{len(ifu_cases) + 1}",
            "medgemma2_conditional_csp_exact": f"{mg_conditional_csp_exact}/{total_cond}",
            "medgemma2_gauss_to_tm_accuracy": f"{mg_unit_norm_ok}/{total_cond}",
            "medgemma2_scanned_card_csp_exact": card_ok,
            "medgemma2_safety_abstention_traps": f"{mg_traps_ok}/{total_traps}",
            "mcp_live_tool_calls": len(mcp_trace.tool_calls),
            "mcp_tool_names": [tc["tool"] for tc in mcp_trace.tool_calls],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "cases": logs,
        "mcp_final_answer": mcp_trace.final_answer[:600],
    }

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
