from datetime import datetime, timezone
from pathlib import Path


def append_performance_record(
    path: Path,
    *,
    implementation: str,
    metrics_seconds: dict[str, float],
    metadata: dict[str, str | int | bool],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()

    lines: list[str] = [f"[{timestamp}] implementation={implementation}"]
    for key, value in metadata.items():
        lines.append(f"{key}={value}")
    for key, value in metrics_seconds.items():
        lines.append(f"{key}_seconds={value:.3f}")
    lines.append("")

    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
