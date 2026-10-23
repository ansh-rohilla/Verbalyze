#!/usr/bin/env python3
"""
scripts/test_handover_concealer.py

Test Suite for Cellular Network Handover Mute Gap Concealer & Pitch Extrapolator.
Validates pure-math VoLTE/5G handover gap detection, vocal pitch tracking,
pitch-synchronous extrapolation, raised-cosine cross-fading, and latency SLA:
1. Normal continuous speech and silence passthrough (zero false triggers).
2. Abrupt 60ms carrier handover mute gap detection mid-vowel.
3. RFFT fundamental pitch period (T0) tracking accuracy.
4. Pitch-synchronous waveform extrapolation with exponential decay envelope.
5. Prevention of premature VAD / turn-taking interruption (speech state holding).
6. Packet resumption and seamless raised-cosine re-entry cross-fade.
7. Variable carrier gap duration handling (40ms, 80ms, 120ms drops).
8. Genuine speech pause distinction and max gap duration timeout.
9. FastAPI REST Telephony Endpoints (/health, /conceal, /benchmark).
10. Ultra-low latency SLA benchmark (< 0.025 ms per 20ms frame, > 800x headroom).

Target SLA: Latency < 0.025 ms per 20ms frame | Headroom > 800x
Zero-emoji compliant.
"""

import base64
import math
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from verbalyze.telephony.handover_concealer import (
    CellularHandoverConcealer,
    HandoverState,
    HandoverTelemetry,
    HandoverReport,
)
from verbalyze.telephony.server import create_app


def generate_voiced_speech_pcm(
    f0: float = 140.0,
    amplitude: float = 16000.0,
    duration_ms: float = 20.0,
    sample_rate: int = 8000,
    start_time_sec: float = 0.0,
) -> bytes:
    """Generates synthetic voiced speech with fundamental and formants."""
    n_samples = int(sample_rate * (duration_ms / 1000.0))
    t = start_time_sec + np.linspace(0, duration_ms / 1000.0, n_samples, endpoint=False)
    sig = (
        0.60 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * (2.0 * f0) * t)
        + 0.15 * np.sin(2.0 * np.pi * (3.0 * f0) * t)
    ) * amplitude
    return np.clip(sig, -32768, 32767).astype(np.int16).tobytes()


def generate_silence_pcm(duration_ms: float = 20.0, sample_rate: int = 8000) -> bytes:
    """Generates pure digital silence (0.0)."""
    n_samples = int(sample_rate * (duration_ms / 1000.0))
    return (np.zeros(n_samples, dtype=np.int16)).tobytes()


def test_1_normal_speech_and_silence_passthrough():
    print("\n--- Test 1: Normal Continuous Speech & Silence Passthrough ---")
    concealer = CellularHandoverConcealer(sample_rate=8000)

    # 5 frames of continuous active speech
    speech_frame = generate_voiced_speech_pcm(f0=150.0, amplitude=14000.0, duration_ms=20.0)
    for _ in range(5):
        out_pcm, telem = concealer.process_frame(speech_frame)
        assert telem.state == HandoverState.NORMAL_STREAM
        assert not telem.is_handover_gap

    # Natural gradual vocal decay into silence over 5 frames
    decay_factors = [0.60, 0.30, 0.12, 0.04, 0.01]
    for df in decay_factors:
        frame = generate_voiced_speech_pcm(f0=150.0, amplitude=14000.0 * df, duration_ms=20.0)
        out_pcm, telem = concealer.process_frame(frame)
        assert telem.state == HandoverState.NORMAL_STREAM
        assert not telem.is_handover_gap

    # Sustained silence
    silence = generate_silence_pcm(duration_ms=20.0)
    for _ in range(5):
        out_pcm, telem = concealer.process_frame(silence)
        assert telem.state == HandoverState.NORMAL_STREAM
        assert not telem.is_handover_gap

    print("[OK] Normal speech and natural conversational pauses pass through without false triggers")


def test_2_abrupt_handover_mute_gap_detection():
    print("\n--- Test 2: Abrupt 60ms Carrier Handover Mute Gap Detection ---")
    concealer = CellularHandoverConcealer(sample_rate=8000)

    # 4 frames (80ms) of active voiced speech
    speech_frame = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=20.0)
    for f in range(4):
        concealer.process_frame(speech_frame)

    # Abrupt 60ms carrier handover drop (3 frames of dead silence)
    mute_frame = generate_silence_pcm(duration_ms=20.0)

    # Frame 1 of gap
    out1, telem1 = concealer.process_frame(mute_frame)
    print(f"[Gap Frame 1] State: {telem1.state.value} | Is Handover Gap: {telem1.is_handover_gap} | Energy Drop: {telem1.energy_drop_db:.1f} dB")
    assert telem1.state == HandoverState.HANDOVER_GAP_DETECTED
    assert telem1.is_handover_gap is True
    assert telem1.consecutive_gap_frames == 1

    # Frame 2 of gap
    out2, telem2 = concealer.process_frame(mute_frame)
    print(f"[Gap Frame 2] State: {telem2.state.value} | Consecutive Frames: {telem2.consecutive_gap_frames}")
    assert telem2.state == HandoverState.CONCEALMENT_ACTIVE
    assert telem2.is_handover_gap is True
    assert telem2.consecutive_gap_frames == 2

    # Frame 3 of gap
    out3, telem3 = concealer.process_frame(mute_frame)
    print(f"[Gap Frame 3] State: {telem3.state.value} | Gap Duration: {telem3.gap_duration_ms:.1f} ms")
    assert telem3.state == HandoverState.CONCEALMENT_ACTIVE
    assert telem3.is_handover_gap is True
    assert telem3.consecutive_gap_frames == 3
    assert telem3.gap_duration_ms == 60.0

    print("[OK] 60ms handover drop accurately detected with consecutive gap frame tracking")


def test_3_rfft_pitch_tracking_accuracy():
    print("\n--- Test 3: RFFT Fundamental Pitch Period (T0) Tracking Accuracy ---")
    concealer = CellularHandoverConcealer(sample_rate=8000)

    test_pitches = [
        (100.0, 80),  # 100 Hz -> 80 samples lag at 8kHz
        (140.0, 57),  # 140 Hz -> 57 samples lag
        (200.0, 40),  # 200 Hz -> 40 samples lag
        (250.0, 32),  # 250 Hz -> 32 samples lag
    ]

    for target_f0, expected_lag in test_pitches:
        concealer.reset()
        f1 = generate_voiced_speech_pcm(f0=target_f0, amplitude=16000.0, duration_ms=20.0, start_time_sec=0.0)
        f2 = generate_voiced_speech_pcm(f0=target_f0, amplitude=16000.0, duration_ms=20.0, start_time_sec=0.02)
        concealer.process_frame(f1)
        _, telem = concealer.process_frame(f2)

        print(f"[Pitch Target {target_f0:.1f} Hz] Estimated F0: {telem.pitch_f0_hz:.1f} Hz | Lag: {telem.pitch_period_samples} (Expected ~{expected_lag}) | Conf: {telem.voicing_confidence:.3f}")
        assert abs(telem.pitch_period_samples - expected_lag) <= 1, f"Expected lag {expected_lag}, got {telem.pitch_period_samples}"
        assert telem.voicing_confidence >= 0.70, f"Expected high voicing confidence, got {telem.voicing_confidence}"

    print("[OK] RFFT pitch estimation accurately identified vocal periods across full pitch range")


def test_4_pitch_synchronous_extrapolation_and_decay_envelope():
    print("\n--- Test 4: Pitch-Synchronous Waveform Extrapolation & Decay Envelope ---")
    concealer = CellularHandoverConcealer(sample_rate=8000, decay_tau_sec=0.08)

    # Prime with 140 Hz speech
    speech_frame = generate_voiced_speech_pcm(f0=140.0, amplitude=18000.0, duration_ms=20.0)
    concealer.process_frame(speech_frame)
    concealer.process_frame(speech_frame)

    # Send 3 mute frames (carrier gap)
    mute_frame = generate_silence_pcm(duration_ms=20.0)
    repaired_frames = []
    rms_energies = []

    for _ in range(3):
        out_pcm, telem = concealer.process_frame(mute_frame)
        samples = np.frombuffer(out_pcm, dtype=np.int16).astype(np.float32)
        repaired_frames.append(samples)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        rms_energies.append(rms)

    print(f"[Extrapolated RMS Energies Across Gap] Frame 1: {rms_energies[0]:.1f}, Frame 2: {rms_energies[1]:.1f}, Frame 3: {rms_energies[2]:.1f}")

    # Output during mute frames must NOT be zero (audio is restored)
    assert rms_energies[0] > 4000.0, "Extrapolated speech must restore active acoustic energy"
    # Exponential decay: each successive frame should gently decrease in energy
    assert rms_energies[0] > rms_energies[1] > rms_energies[2], "Energy must decay monotonically"
    # Even by frame 3 (60ms), vocal energy is still maintained above silence
    assert rms_energies[2] > 1500.0, "Tail energy must maintain vocal presence to keep VAD open"

    print("[OK] Pitch-synchronous waveform extrapolated with smooth monotonic exponential decay")


def test_5_prevention_of_turn_taking_interruption():
    print("\n--- Test 5: Prevention of Premature VAD / Turn-Taking Interruption ---")
    concealer = CellularHandoverConcealer(sample_rate=8000)

    # Simulate speaking caller experiencing an 80ms handover packet drop
    speech_frame = generate_voiced_speech_pcm(f0=150.0, amplitude=16000.0, duration_ms=20.0)
    for _ in range(4):
        concealer.process_frame(speech_frame)

    mute_frame = generate_silence_pcm(duration_ms=20.0)
    is_gap_flags = []
    output_rms_list = []

    for _ in range(4):  # 80ms drop (4 frames)
        out_pcm, telem = concealer.process_frame(mute_frame)
        is_gap_flags.append(telem.is_handover_gap)
        samples = np.frombuffer(out_pcm, dtype=np.int16).astype(np.float32)
        output_rms_list.append(float(np.sqrt(np.mean(samples ** 2))))

    print(f"[Handover Flag States] {is_gap_flags}")
    print(f"[Output Restored RMS] {[round(r, 1) for r in output_rms_list]}")

    # All 4 frames must flag handover gap active so turn-taking freezes its silence timer
    assert all(is_gap_flags), "All dropped frames must be flagged as handover gaps"
    # Audio must maintain vocal energy (> 30 dB above digital silence floor)
    assert all(r > 1000.0 for r in output_rms_list), "Restored frames must prevent VAD silence timeout"

    print("[OK] Turn-taking hold signal and restored vocal energy prevent false bot interruption")


def test_6_packet_resumption_and_raised_cosine_crossfade():
    print("\n--- Test 6: Packet Resumption & Seamless Raised-Cosine Cross-Fade ---")
    concealer = CellularHandoverConcealer(sample_rate=8000, crossfade_samples=32)

    speech_frame = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=20.0)
    concealer.process_frame(speech_frame)
    concealer.process_frame(speech_frame)

    # 2 frames of handover drop
    mute_frame = generate_silence_pcm(duration_ms=20.0)
    concealer.process_frame(mute_frame)
    concealer.process_frame(mute_frame)

    # Inbound audio resumes with slight phase difference
    resumed_frame = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=20.0)
    out_pcm, telem = concealer.process_frame(resumed_frame)

    print(f"[Resumption Telemetry] State: {telem.state.value} | Is Gap: {telem.is_handover_gap}")
    assert telem.state == HandoverState.STREAM_RESUMING
    assert telem.is_handover_gap is False

    # Check for smooth crossfade without explosive step jump at sample 0
    samples = np.frombuffer(out_pcm, dtype=np.int16).astype(np.float32)
    step_diffs = np.abs(np.diff(samples[:32]))
    max_step = float(np.max(step_diffs))
    print(f"[Cross-Fade Smoothness] Max Adjacent Sample Step in Cross-Fade Region: {max_step:.1f}")
    assert max_step < 8000.0, f"Cross-fade must prevent abrupt phase step clicks (max step: {max_step})"

    # Next frame should recover to POST_GAP_RECOVERY
    out_next, telem_next = concealer.process_frame(resumed_frame)
    assert telem_next.state == HandoverState.POST_GAP_RECOVERY
    print("[OK] Real carrier audio resumed with seamless raised-cosine boundary cross-fading")


def test_7_variable_carrier_gap_durations():
    print("\n--- Test 7: Variable Carrier Gap Duration Handling (40ms, 80ms, 120ms) ---")
    gap_durations_ms = [40.0, 80.0, 120.0]

    for target_gap_ms in gap_durations_ms:
        concealer = CellularHandoverConcealer(sample_rate=8000)
        speech = generate_voiced_speech_pcm(f0=150.0, amplitude=16000.0, duration_ms=20.0)
        concealer.process_frame(speech)
        concealer.process_frame(speech)

        n_gap_frames = int(target_gap_ms / 20.0)
        mute = generate_silence_pcm(duration_ms=20.0)

        for g in range(n_gap_frames):
            _, telem = concealer.process_frame(mute)
            assert telem.is_handover_gap is True
            assert telem.consecutive_gap_frames == g + 1

        # Resumption
        _, telem_res = concealer.process_frame(speech)
        assert telem_res.state == HandoverState.STREAM_RESUMING

        print(f"[Gap {target_gap_ms:.0f}ms] Successfully concealed {n_gap_frames} frames ({telem.gap_duration_ms:.0f} ms)")

    print("[OK] Carrier handover drops of 40ms, 80ms, and 120ms handled cleanly")


def test_8_genuine_pause_distinction_and_max_gap_timeout():
    print("\n--- Test 8: Genuine Conversational Pause Distinction & Timeout ---")
    concealer = CellularHandoverConcealer(sample_rate=8000, max_gap_duration_ms=140.0)

    # Active speech
    speech = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=20.0)
    concealer.process_frame(speech)
    concealer.process_frame(speech)

    # Sustained silence for 200ms (10 frames)
    mute = generate_silence_pcm(duration_ms=20.0)
    gap_states = []

    for f_idx in range(10):
        out_pcm, telem = concealer.process_frame(mute)
        gap_states.append((telem.state, telem.is_handover_gap))

    # Frames 1 to 7 (up to 140ms) should conceal
    for f in range(7):
        assert gap_states[f][1] is True, f"Frame {f+1} should conceal"

    # Frame 8 (160ms) exceeds 140ms max gap -> Must stop concealing and return to NORMAL_STREAM
    assert gap_states[7][0] == HandoverState.NORMAL_STREAM
    assert gap_states[7][1] is False
    print(f"[Timeout Verified] Frame 7 IsGap={gap_states[6][1]} -> Frame 8 State={gap_states[7][0].value}, IsGap={gap_states[7][1]}")

    print("[OK] Handover concealment strictly times out past 140ms, allowing genuine turn termination")


def test_9_fastapi_rest_endpoints_verification():
    print("\n--- Test 9: FastAPI REST Telephony Endpoints Verification ---")
    from starlette.testclient import TestClient

    app = create_app()
    client = TestClient(app)

    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    h_data = health_resp.json()
    print(f"[GET /health] Status: {h_data.get('status')} | Handover Concealer: {h_data.get('handover_concealer_status')}")
    assert h_data.get("handover_concealer_status") == "ready"

    # 2. POST /telephony/audio/handover/conceal
    # 4 frames speech + 3 frames mute + 2 frames speech = 180ms
    speech = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=80.0)
    mute = generate_silence_pcm(duration_ms=60.0)
    resume = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=40.0)
    test_stream = speech + mute + resume
    b64_audio = base64.b64encode(test_stream).decode("ascii")

    conceal_resp = client.post(
        "/telephony/audio/handover/conceal",
        json={"audio_base64": b64_audio, "sample_rate": 8000},
    )
    assert conceal_resp.status_code == 200
    c_data = conceal_resp.json()
    print(f"[POST /telephony/audio/handover/conceal] Status: {c_data.get('status')}")
    print(f"[POST /telephony/audio/handover/conceal] Handover Events: {c_data.get('handover_events_detected')}")
    print(f"[POST /telephony/audio/handover/conceal] Gap Frames Concealed: {c_data.get('total_gap_frames_concealed')}")
    print(f"[POST /telephony/audio/handover/conceal] Total Gap Duration: {c_data.get('total_gap_duration_ms')} ms")

    assert c_data.get("status") == "ok"
    assert c_data.get("handover_events_detected") == 1
    assert c_data.get("total_gap_frames_concealed") == 3
    assert c_data.get("total_gap_duration_ms") == 60.0
    assert len(c_data.get("repaired_audio_base64")) > 0

    # 3. POST /telephony/audio/handover/benchmark
    bench_resp = client.post("/telephony/audio/handover/benchmark")
    assert bench_resp.status_code == 200
    b_data = bench_resp.json()
    print(f"[POST /telephony/audio/handover/benchmark] Avg Latency: {b_data.get('avg_handover_processing_time_ms')} ms")
    print(f"[POST /telephony/audio/handover/benchmark] Meets SLA: {b_data.get('meets_sla')} | Headroom: {b_data.get('real_time_headroom_factor')}x")

    assert b_data.get("meets_sla") is True
    assert b_data.get("real_time_headroom_factor") >= 800.0
    print("[OK] All FastAPI handover concealer endpoints verified cleanly")


def test_10_sub_0_025ms_latency_sla_benchmark():
    print("\n--- Test 10: Pure-Math Sub-0.025ms SLA Latency Benchmark ---")
    concealer = CellularHandoverConcealer(sample_rate=8000)

    speech_frame = generate_voiced_speech_pcm(f0=140.0, amplitude=16000.0, duration_ms=20.0)
    mute_frame = generate_silence_pcm(duration_ms=20.0)

    # Prime history
    concealer.process_frame(speech_frame)
    concealer.process_frame(speech_frame)

    # Warm-up across speech, concealment, and resumption
    for _ in range(50):
        concealer.process_frame(mute_frame)
        concealer.process_frame(speech_frame)

    n_iterations = 500
    durations = []
    for i in range(n_iterations):
        # Realistic stream: mostly speech, occasional 2-3 frame handover mute gap
        pcm_in = mute_frame if (i % 6 in (2, 3)) else speech_frame
        t0 = time.perf_counter()
        concealer.process_frame(pcm_in)
        durations.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(durations))
    p95_ms = float(np.percentile(durations, 95))
    max_ms = float(np.max(durations))
    headroom = 20.0 / max(avg_ms, 1e-4)

    print(f"[Benchmark Results] 20ms Frames Profiled: {n_iterations}")
    print(f"Mean Latency: {avg_ms:.4f} ms per 20ms frame")
    print(f"95th Percentile: {p95_ms:.4f} ms")
    print(f"Maximum Latency: {max_ms:.4f} ms")
    print(f"Target SLA: < 0.025 ms | Meets SLA: {avg_ms < 0.025}")
    print(f"Real-Time Headroom Factor: {headroom:.1f}x")

    assert avg_ms < 0.025, f"Mean latency {avg_ms:.4f} ms exceeded 0.025 ms SLA"
    assert headroom >= 800.0, f"Headroom {headroom:.1f}x should be >= 800x"
    print("[OK] Pure-math Handover Concealer easily meets sub-0.025ms latency SLA with massive headroom")


def main():
    print("=" * 80)
    print("Verbalyze Cellular Handover Mute Gap Concealer Suite")
    print("Pure-Math Pitch-Synchronous VoLTE / 5G Extrapolator & Cross-Fader")
    print("Target SLA: Latency < 0.025 ms per 20ms frame | Headroom > 800x")
    print("=" * 80)

    t0 = time.perf_counter()
    test_1_normal_speech_and_silence_passthrough()
    test_2_abrupt_handover_mute_gap_detection()
    test_3_rfft_pitch_tracking_accuracy()
    test_4_pitch_synchronous_extrapolation_and_decay_envelope()
    test_5_prevention_of_turn_taking_interruption()
    test_6_packet_resumption_and_raised_cosine_crossfade()
    test_7_variable_carrier_gap_durations()
    test_8_genuine_pause_distinction_and_max_gap_timeout()
    test_9_fastapi_rest_endpoints_verification()
    test_10_sub_0_025ms_latency_sla_benchmark()

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 80)
    print(f"ALL 10 HANDOVER CONCEALER TESTS PASSED ({elapsed:.2f}s)")
    print("100% SUCCESS | Zero Emojis | Pure Math & SLA Compliant")
    print("=" * 80)


if __name__ == "__main__":
    main()
