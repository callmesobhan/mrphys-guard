"""Local MedGemma 2 Vendor Implant IFU Extractor, Multimodal sCT Triage & Zero-PHI MCP Client for mrphys-guard.

Bridges unstructured clinical MR-safety artifacts into mrphys-guard's formal deterministic CSP:
  1. `extract_implant_spec_with_medgemma(ifu_text=..., image_path=...)`:
     Parses unstructured manufacturer MR-Conditional IFU excerpts or scanned patient implant wallet
     cards (text or PNG image) via MedGemma 2 into a strict Pydantic `ImplantConditionSpec`,
     automatically converting gauss/cm -> T/m (`100 G/cm = 1 T/m`) and enforcing the EXACT same
     hard ASTM F2503 safety abstention gate (`gate_implant_labeling`) on `MR_UNSAFE` / `UNSPECIFIED`.
  2. `audit_sct_slice_with_medgemma(image_path=...)`:
     Multimodal visual triage of side-by-side MRI + synthetic-CT axial slices at dark-MRI blind spots
     to classify suspected bone-to-air swaps, missing metallic hip artifacts, or rectal gas pockets.
  3. `run_medgemma_mcp_session(prompt=...)`:
     Local zero-PHI Ollama tool-calling loop over `mrphys_guard.harness.mcp_server.MCP_TOOLS`.

RESEARCH SOFTWARE — NOT A MEDICAL DEVICE. Never replaces manufacturer IFU or MRSO sign-off.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mrphys_guard.harness.mcp_server import MCP_TOOLS, _dispatch_tool
from mrphys_guard.ir import ImplantConditionSpec, MRSafetyLabel, RFCoilType
from mrphys_guard.provenance import gate_implant_labeling

ChatFn = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]]

_JSON_BLOCK = re.compile(r"\{[\s\S]*\}")
_THOUGHT_BLOCK = re.compile(r"<(?:thought|think)>[\s\S]*?</(?:thought|think)>", re.IGNORECASE)


def _parse_json_object(raw: str) -> dict[str, Any]:
    cleaned = _THOUGHT_BLOCK.sub("", raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_BLOCK.search(cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class OllamaMedGemmaClient:
    """Zero-dependency stdlib HTTP client for local Ollama MedGemma 2 (text + vision + tools)."""

    def __init__(
        self,
        model: str = "medgemma2",
        base_url: str = "http://127.0.0.1:11434",
        *,
        timeout: float = 120.0,
        think: bool = False,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.think = think
        self._chat_fn = chat_fn

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        if self._chat_fn is not None:
            return self._chat_fn(messages, tools)

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            # MedGemma 2 / Gemma 4 native multi-tool routing benefits significantly from thinking mode
            # when selecting across large MCP catalogs (9 tools); keep JSON extraction fast with self.think.
            "think": True if tools else self.think,
            "options": {"temperature": 0.0, "num_predict": 1024},
            "messages": messages,
        }
        if json_mode and not tools:
            payload["format"] = "json"
        if tools:
            payload["tools"] = tools

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"MedGemma 2 local Ollama request failed ({self.base_url}, model={self.model!r}): {exc}"
            ) from exc


_IFU_EXTRACT_SYSTEM = (
    "You are an MR Safety Officer (MRSO) and IEC 60601-2-33 / ASTM F2503 implant labeling abstractor. "
    "Extract exact MR safety conditions from the provided manufacturer IFU text or scanned implant card "
    "into STRICT JSON.\n"
    "CRITICAL SAFETY & UNIT RULES:\n"
    "1. `mr_status` MUST be one of: 'MR_SAFE', 'MR_CONDITIONAL', 'MR_UNSAFE', 'UNSPECIFIED'.\n"
    "   - If the document states 'MR Unsafe', 'ferromagnetic', 'do not scan', or 'contraindicated for MRI', "
    "     set `mr_status` = 'MR_UNSAFE'.\n"
    "   - If MR safety status or mandatory field/RF conditions are unknown/missing/not tested, set "
    "     `mr_status` = 'UNSPECIFIED'. NEVER guess or invent limits!\n"
    "2. Convert spatial magnetic field gradient to Tesla/meter (T/m): 100 gauss/cm = 1.0 T/m "
    "(e.g., 2000 gauss/cm = 20.0 T/m; 3000 gauss/cm = 30.0 T/m; 720 gauss/cm = 7.2 T/m).\n"
    "3. Extract `allowed_b0_T` as a list of floats in Tesla (e.g., [1.5] or [1.5, 3.0]).\n"
    "4. Extract `max_b1_rms_uT` (microtesla), `max_wb_sar_W_per_kg` (W/kg), `max_head_sar_W_per_kg` (W/kg), "
    "`max_slew_rate_T_per_m_s` (T/m/s), `max_db_dt_T_per_s` (T/s), `max_active_scan_time_min` (minutes).\n"
    "5. Use null for any numeric limit not stated in the IFU.\n"
    "6. `allowed_rf_coils` entries must be chosen from: "
    "'whole_body_circularly_polarized', 'tx_rx_head_only', 'tx_rx_extremity', 'multi_transmit_parallel' (or null).\n"
    "Return ONLY valid JSON:\n"
    '{"device_id": str, "device_name": str, "category": str, '
    '"mr_status": "MR_SAFE"|"MR_CONDITIONAL"|"MR_UNSAFE"|"UNSPECIFIED", '
    '"allowed_b0_T": [float]|null, "max_spatial_gradient_T_per_m": float|null, '
    '"max_b1_rms_uT": float|null, "max_wb_sar_W_per_kg": float|null, '
    '"max_head_sar_W_per_kg": float|null, "max_slew_rate_T_per_m_s": float|null, '
    '"max_db_dt_T_per_s": float|null, "max_active_scan_time_min": float|null, '
    '"allowed_rf_coils": [str]|null, "requires_isocenter_exclusion": bool}'
)


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if f >= 0.0 else None
    except (TypeError, ValueError):
        return None


def _parse_coils(raw: Any) -> list[RFCoilType] | None:
    if not isinstance(raw, list) or not raw:
        return None
    valid = {c.value: c for c in RFCoilType}
    out: list[RFCoilType] = []
    for item in raw:
        key = str(item).strip().lower()
        if key in valid:
            out.append(valid[key])
        elif "head" in key:
            out.append(RFCoilType.TX_RX_HEAD)
        elif "body" in key or "cp" in key or "quadrature" in key:
            out.append(RFCoilType.WHOLE_BODY_CP)
        elif "extremity" in key:
            out.append(RFCoilType.TX_RX_EXTREMITY)
        elif "parallel" in key or "multix" in key:
            out.append(RFCoilType.MULTI_TRANSMIT_PARALLEL)
    return list(dict.fromkeys(out)) or None


def extract_implant_spec_with_medgemma(
    ifu_text: str | None = None,
    *,
    image_path: str | Path | None = None,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
    enforce_safety_gate: bool = True,
) -> ImplantConditionSpec:
    """Extract an ASTM F2503 / IEC 60601-2-33 ImplantConditionSpec from unstructured IFU text or card image.

    When `enforce_safety_gate=True` (default), immediately runs `gate_implant_labeling(spec)`, raising
    a hard `AbstentionError` if the device is `MR_UNSAFE` or `UNSPECIFIED`.
    """
    if not ifu_text and image_path is None:
        raise ValueError("Provide either `ifu_text` or `image_path`.")

    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    user_msg: dict[str, Any] = {
        "role": "user",
        "content": (
            f"Extract the ASTM F2503 / IEC 60601-2-33 MR safety conditions into JSON:\n\n{ifu_text}"
            if ifu_text
            else "Read this scanned MRI implant safety card / IFU image and extract the ASTM F2503 / IEC 60601-2-33 MR safety conditions into JSON."
        ),
    }
    if image_path is not None:
        user_msg["images"] = [base64.b64encode(Path(image_path).read_bytes()).decode("ascii")]

    resp = mg.chat(
        [{"role": "system", "content": _IFU_EXTRACT_SYSTEM}, user_msg],
        json_mode=True,
    )
    parsed = _parse_json_object(str((resp.get("message") or {}).get("content") or ""))

    raw_status = str(parsed.get("mr_status") or "UNSPECIFIED").strip().upper().replace(" ", "_")
    try:
        mr_status = MRSafetyLabel(raw_status)
    except ValueError:
        mr_status = MRSafetyLabel.UNSPECIFIED

    raw_b0 = parsed.get("allowed_b0_T")
    allowed_b0: list[float] | None = None
    if isinstance(raw_b0, list):
        vals = [float(x) for x in raw_b0 if isinstance(x, (int, float)) and 0.1 <= float(x) <= 14.0]
        if vals:
            allowed_b0 = vals
    elif isinstance(raw_b0, (int, float)) and 0.1 <= float(raw_b0) <= 14.0:
        allowed_b0 = [float(raw_b0)]

    # Defensive gauss/cm -> T/m auto-normalization if model returned > 200 (e.g. 2000 G/cm)
    sg = _opt_float(parsed.get("max_spatial_gradient_T_per_m"))
    if sg is not None and sg > 200.0:
        sg = sg / 100.0

    # If labeled MR_CONDITIONAL but BOTH field strength AND RF limits are missing -> fail-safe UNSPECIFIED
    max_b1 = _opt_float(parsed.get("max_b1_rms_uT"))
    max_wb = _opt_float(parsed.get("max_wb_sar_W_per_kg"))
    max_head = _opt_float(parsed.get("max_head_sar_W_per_kg"))
    if mr_status is MRSafetyLabel.MR_CONDITIONAL and allowed_b0 is None and max_b1 is None and max_wb is None and max_head is None:
        mr_status = MRSafetyLabel.UNSPECIFIED

    dev_name = str(parsed.get("device_name") or "Extracted Implant").strip()
    dev_id = re.sub(r"[^a-z0-9_]+", "_", str(parsed.get("device_id") or dev_name).lower()).strip("_") or "extracted_implant"
    scan_time = _opt_float(parsed.get("max_active_scan_time_min"))
    if scan_time is not None and scan_time <= 0.0:
        scan_time = None

    spec = ImplantConditionSpec(
        device_id=dev_id,
        device_name=dev_name,
        category=str(parsed.get("category") or "medical_implant").strip(),
        mr_status=mr_status,
        source_note=f"Extracted via local MedGemma 2 ({mg.model}) — REQUIRES MRSO / MANUFACTURER IFU VERIFICATION.",
        allowed_b0_T=allowed_b0,
        max_spatial_gradient_T_per_m=sg,
        max_b1_rms_uT=max_b1,
        max_wb_sar_W_per_kg=max_wb,
        max_head_sar_W_per_kg=max_head,
        max_slew_rate_T_per_m_s=_opt_float(parsed.get("max_slew_rate_T_per_m_s")),
        max_db_dt_T_per_s=_opt_float(parsed.get("max_db_dt_T_per_s")),
        max_active_scan_time_min=scan_time,
        allowed_rf_coils=_parse_coils(parsed.get("allowed_rf_coils")),
        requires_isocenter_exclusion=bool(parsed.get("requires_isocenter_exclusion", False)),
    )

    if enforce_safety_gate:
        gate_implant_labeling(spec)
    return spec


@dataclass
class SCTVisualTriageResult:
    """Multimodal MedGemma 2 pre-audit of a paired MRI / synthetic-CT axial slice."""

    suspected_bone_to_air_swap: bool
    suspected_missing_metal: bool
    suspected_air_cavity_ere_risk: bool
    recommended_action: str
    summary: str


_SCT_TRIAGE_SYSTEM = (
    "You are an MR-only radiotherapy physics QA auditor. Inspect the provided paired MRI / synthetic-CT "
    "(sCT) visualization for known sCT failure modes: cortical bone misclassified as air, missing high-HU "
    "metallic hip/dental implant artifact, or large rectal/sinus air cavities posing 1.5T ERE hotspot risk.\n"
    'Return ONLY JSON: {"suspected_bone_to_air_swap": bool, "suspected_missing_metal": bool, '
    '"suspected_air_cavity_ere_risk": bool, "recommended_action": "PASS"|"PHYSICS_AUDIT"|"HOLD", "summary": str}'
)


def audit_sct_slice_with_medgemma(
    image_path: str | Path,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
) -> SCTVisualTriageResult:
    """Run multimodal visual pre-triage on a paired MRI/sCT slice PNG via MedGemma 2."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    img_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
    resp = mg.chat(
        [
            {"role": "system", "content": _SCT_TRIAGE_SYSTEM},
            {
                "role": "user",
                "content": "Inspect this paired MRI / synthetic-CT slice image and flag any sCT failure modes or ERE risks.",
                "images": [img_b64],
            },
        ],
        json_mode=True,
    )
    d = _parse_json_object(str((resp.get("message") or {}).get("content") or ""))
    return SCTVisualTriageResult(
        suspected_bone_to_air_swap=bool(d.get("suspected_bone_to_air_swap", False)),
        suspected_missing_metal=bool(d.get("suspected_missing_metal", False)),
        suspected_air_cavity_ere_risk=bool(d.get("suspected_air_cavity_ere_risk", False)),
        recommended_action=str(d.get("recommended_action") or "PHYSICS_AUDIT"),
        summary=str(d.get("summary") or "").strip(),
    )


@dataclass
class MCPSessionTrace:
    """Auditable trace of a local MedGemma 2 native tool-calling session over mrphys-guard MCP tools."""

    prompt: str
    final_answer: str
    tool_calls: list[dict[str, Any]]
    rounds: int


def run_medgemma_mcp_session(
    prompt: str,
    *,
    client: OllamaMedGemmaClient | None = None,
    model: str = "medgemma2",
    base_url: str = "http://127.0.0.1:11434",
    max_rounds: int = 5,
) -> MCPSessionTrace:
    """Drive mrphys-guard's deterministic MCP tools locally using MedGemma 2 native tool calling."""
    mg = client or OllamaMedGemmaClient(model=model, base_url=base_url)
    tools = [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema["description"],
                "parameters": schema["inputSchema"],
            },
        }
        for schema in MCP_TOOLS
    ]
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a local MR-physics safety assistant. NEVER guess SAR, B1+rms, distortion, "
                "or ERE numbers—ALWAYS call the deterministic mrphys-guard tools and report exact tool outputs."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    executed: list[dict[str, Any]] = []
    final_text = ""
    rounds = 0
    for _ in range(max_rounds):
        rounds += 1
        resp = mg.chat(messages, tools=tools)
        msg = resp.get("message") or {}
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            final_text = str(msg.get("content") or "")
            break
        for tc in calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                raw_args = _parse_json_object(raw_args)
            try:
                out = _dispatch_tool(name, dict(raw_args))
                is_err = False
            except Exception as exc:  # noqa: BLE001
                out = {"error": str(exc)}
                is_err = True
            executed.append({"tool": name, "arguments": raw_args, "output": out, "is_error": is_err})
            messages.append({"role": "tool", "name": name, "content": json.dumps(out)})
    return MCPSessionTrace(prompt=prompt, final_answer=final_text, tool_calls=executed, rounds=rounds)
