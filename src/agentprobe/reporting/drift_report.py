"""Self-contained HTML reporting for AgentProbe reliability drift analysis."""

from __future__ import annotations

from pathlib import Path

from agentprobe.analysis.drift import DriftReport, RunTrendPoint
from agentprobe.reporting.html_report import _get_template_environment


def _build_svg_polyline(
    points: list[RunTrendPoint],
    attr: str,
    *,
    width: int = 520,
    height: int = 120,
    pad: int = 14,
) -> str:
    """Build SVG polyline coordinates for a [0, 1] rate metric across run history."""
    if not points:
        return ""
    if len(points) == 1:
        y = height - pad - float(getattr(points[0], attr)) * (height - 2 * pad)
        return f"{pad},{y:.1f} {width - pad},{y:.1f}"

    coords: list[str] = []
    usable_w = max(1, width - 2 * pad)
    usable_h = max(1, height - 2 * pad)
    step_x = usable_w / (len(points) - 1)
    for idx, pt in enumerate(points):
        val = min(1.0, max(0.0, float(getattr(pt, attr))))
        x = pad + idx * step_x
        y = height - pad - val * usable_h
        coords.append(f"{x:.1f},{y:.1f}")
    return " ".join(coords)


def render_drift_html(report: DriftReport) -> str:
    """Render a DriftReport into an offline self-contained HTML dashboard."""
    environment = _get_template_environment()
    template = environment.get_template("drift_report.html.j2")
    return template.render(
        report=report,
        success_polyline=_build_svg_polyline(report.history, "success_rate"),
        passk_polyline=_build_svg_polyline(report.history, "pass_pow_k"),
    )


def write_drift_html(report: DriftReport, output_path: str | Path) -> Path:
    """Generate and save a self-contained HTML reliability drift report."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_drift_html(report), encoding="utf-8")
    return destination
