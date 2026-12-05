"""Safe Windows CMD / PowerShell diagnostics & command execution for Sirva.

Provides:
- Real Windows Battery Health Report (`powercfg /batteryreport` HTML parser -> Design vs Full Capacity, Health %, Cycle Count)
- Safe Windows CMD runner (`run_cmd_command`) with destructive-command guardrails & Siri Terminal Card output
- Live Network & Wi-Fi diagnostics (`ipconfig` + `netsh wlan show interfaces`)
- Top CPU / RAM process inspector (`psutil` / `tasklist`)
"""

from __future__ import annotations

import os
import platform
import re
import socket
import subprocess
import tempfile
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


# Guardrail blocking catastrophic destructive disk/OS commands
_BLOCKED_CMD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bformat\s+[a-z]:", re.I), "Formatting drives is blocked for safety."),
    (re.compile(r"\bdiskpart\b", re.I), "diskpart disk-partition editing is blocked for safety."),
    (re.compile(r"\b(?:rd|rmdir)\b.*\s/[sq].*(?:c:\\|%systemroot%|\\windows)", re.I), "Recursive system folder deletion is blocked for safety."),
    (re.compile(r"\bdel\b.*\s/[fsq].*(?:c:\\|%systemroot%|\\windows)", re.I), "Recursive system file deletion is blocked for safety."),
    (re.compile(r"\brm\s+-rf\s+/(?:\s|$)", re.I), "Root filesystem deletion is blocked for safety."),
    (re.compile(r"\bbcdedit\b.*(?:/delete|/set)", re.I), "Bootloader modification is blocked for safety."),
    (re.compile(r"\breg\s+delete\s+hklm", re.I), "Deleting HKLM registry hives is blocked for safety."),
    (re.compile(r"\bcipher\s+/w", re.I), "Disk wiping via cipher is blocked for safety."),
)


def is_safe_cmd(command: str) -> tuple[bool, str]:
    """Validate that a CMD command does not contain destructive drive/OS wipe patterns."""
    cmd = (command or "").strip()
    if not cmd:
        return False, "Command cannot be empty."
    for pat, reason in _BLOCKED_CMD_PATTERNS:
        if pat.search(cmd):
            return False, reason
    return True, ""


def run_cmd_command(command: str, timeout: float = 15.0) -> dict[str, Any]:
    """Execute a safe Windows CMD (or shell) command silently and render output in Sirva's Terminal Card."""
    cmd = command.strip()
    safe, reason = is_safe_cmd(cmd)
    if not safe:
        return {"ok": False, "error": reason}

    try:
        if platform.system() == "Windows":
            args = ["cmd.exe", "/c", cmd]
        else:
            args = ["/bin/sh", "-c", cmd]

        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(2.0, min(30.0, float(timeout))),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        combined = stdout if stdout else stderr
        if stdout and stderr and proc.returncode != 0:
            combined = f"{stdout}\n{stderr}"
        if not combined:
            combined = f"(Command completed with exit code {proc.returncode})"

        # Keep Terminal Card crisp & readable
        lines = combined.splitlines()
        preview = "\n".join(lines[:28])
        if len(preview) > 1800:
            preview = preview[:1800] + "\n... (output truncated)"

        card = {
            "kind": "terminal",
            "title": "Command Prompt (CMD)",
            "command": cmd,
            "output": preview,
            "exit_code": proc.returncode,
            "file_path": "",
        }
        first_line = lines[0][:140] if lines else "Done."
        return {
            "ok": proc.returncode == 0,
            "command": cmd,
            "exit_code": proc.returncode,
            "output": combined[:6000],
            "rich_card": card,
            "badge": f"CMD: {cmd.split()[0][:18]}",
            "message": f"Ran `{cmd}` — {first_line}" if proc.returncode == 0 else f"Command exited with code {proc.returncode}: {first_line}",
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Command `{cmd}` timed out after {int(timeout)}s."}
    except Exception as exc:
        return {"ok": False, "error": f"Could not run command `{cmd}`: {exc}"}


def _extract_mwh(text: str) -> int | None:
    m = re.search(r"([\d,]+)\s*mWh", text, re.I)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_battery_report_html(html_text: str) -> dict[str, Any]:
    """Parse Design Capacity, Full Charge Capacity, Cycle Count, and Name from Windows battery-report.html."""
    out: dict[str, Any] = {}
    if not html_text:
        return out

    # Strip tags row-by-row for resilient parsing across Windows 10 & Windows 11 builds
    def _find_field(label: str) -> str:
        pat = re.compile(
            rf"<td[^>]*>\s*(?:<[^>]+>\s*)*{re.escape(label)}(?:\s*</[^>]+>)*\s*</td>\s*<td[^>]*>(.*?)</td>",
            re.I | re.S,
        )
        m = pat.search(html_text)
        if not m:
            return ""
        cleaned = re.sub(r"<[^>]+>", " ", m.group(1))
        return re.sub(r"\s+", " ", cleaned).strip()

    design_raw = _find_field("DESIGN CAPACITY")
    full_raw = _find_field("FULL CHARGE CAPACITY")
    cycle_raw = _find_field("CYCLE COUNT")
    name_raw = _find_field("NAME")
    chem_raw = _find_field("CHEMISTRY")

    design_mwh = _extract_mwh(design_raw)
    full_mwh = _extract_mwh(full_raw)
    if design_mwh:
        out["design_mwh"] = design_mwh
    if full_mwh:
        out["full_charge_mwh"] = full_mwh
    if design_mwh and full_mwh and design_mwh > 0:
        health = min(100.0, round((full_mwh / design_mwh) * 100.0, 1))
        out["health_pct"] = health
    if cycle_raw and re.search(r"\d+", cycle_raw):
        out["cycle_count"] = int(re.search(r"\d+", cycle_raw).group(0))  # type: ignore[union-attr]
    if name_raw:
        out["battery_name"] = name_raw
    if chem_raw:
        out["chemistry"] = chem_raw
    return out


def check_battery_health() -> dict[str, Any]:
    """Run Windows `powercfg /batteryreport` via CMD and display a Siri Battery Health Card."""
    current_pct: int | None = None
    plugged: bool | None = None
    if psutil is not None:
        try:
            b = psutil.sensors_battery()
            if b is not None:
                current_pct = int(round(b.percent))
                plugged = bool(b.power_plugged)
        except Exception:
            pass

    parsed: dict[str, Any] = {}
    report_path_str = ""

    if platform.system() == "Windows":
        try:
            report_dir = Path(tempfile.gettempdir()) / "sirva_reports"
            report_dir.mkdir(parents=True, exist_ok=True)
            report_file = report_dir / "battery-report.html"
            subprocess.run(
                ["cmd.exe", "/c", f'powercfg /batteryreport /output "{report_file}"'],
                capture_output=True,
                text=True,
                timeout=12,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            if report_file.exists():
                report_path_str = str(report_file)
                html_text = report_file.read_text(encoding="utf-8", errors="replace")
                parsed = parse_battery_report_html(html_text)
        except Exception:
            pass

    if "health_pct" in parsed:
        health = float(parsed["health_pct"])
        if health >= 85:
            grade = "Excellent"
        elif health >= 75:
            grade = "Good"
        elif health >= 60:
            grade = "Fair"
        else:
            grade = "Needs Replacement Soon"

        design = parsed.get("design_mwh", 0)
        full = parsed.get("full_charge_mwh", 0)
        cycles = parsed.get("cycle_count")
        charge_str = f"{current_pct}% ({'Charging' if plugged else 'On Battery'})" if current_pct is not None else "Detected"

        lines = [
            f"Health Status:        {health:.1f}% ({grade})",
            f"Current Charge:       {charge_str}",
            f"Full Charge Capacity: {full:,} mWh",
            f"Design Capacity:      {design:,} mWh",
        ]
        if cycles is not None:
            lines.append(f"Cycle Count:          {cycles}")
        if parsed.get("chemistry"):
            lines.append(f"Chemistry:            {parsed['chemistry']}")

        card = {
            "kind": "terminal",
            "title": f"🔋 Battery Health — {health:.1f}% ({grade})",
            "command": "powercfg /batteryreport",
            "output": "\n".join(lines),
            "exit_code": 0,
            "file_path": report_path_str,
            "file_label": "Open Full Windows Battery Report →",
        }
        return {
            "ok": True,
            "health_pct": health,
            "grade": grade,
            "design_mwh": design,
            "full_charge_mwh": full,
            "cycle_count": cycles,
            "report_path": report_path_str,
            "rich_card": card,
            "badge": f"🔋 Health {health:.0f}% ({grade})",
            "message": (
                f"Your battery health is {health:.1f}% ({grade}) — full charge capacity is "
                f"{full:,} mWh out of {design:,} mWh design capacity"
                + (f" after {cycles} cycles." if cycles is not None else ".")
            ),
        }

    # Fallback (desktop PC or non-Windows)
    if current_pct is not None:
        status = "Charging" if plugged else "On Battery"
        card = {
            "kind": "metric",
            "category": "Battery Status",
            "expression": status,
            "value": f"🔋 {current_pct}%",
            "detail": "Detailed powercfg wear report is available on Windows laptops with a battery.",
        }
        return {
            "ok": True,
            "percent": current_pct,
            "rich_card": card,
            "badge": f"🔋 Battery {current_pct}%",
            "message": f"Your battery is currently at {current_pct}% ({status.lower()}).",
        }

    return {
        "ok": True,
        "has_battery": False,
        "badge": "⚡ AC Power",
        "message": "No laptop battery was detected (desktop/AC power).",
    }


def get_network_info() -> dict[str, Any]:
    """Check local IP, Wi-Fi SSID/signal, and connectivity via Windows CMD (`ipconfig` + `netsh`)."""
    from sirva.voice.offline_stt import is_internet_available

    online = is_internet_available()
    hostname = socket.gethostname()
    local_ip = "Unavailable"
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
    except Exception:
        try:
            local_ip = socket.gethostbyname(hostname)
        except Exception:
            pass

    lines = [
        f"Status:    {'Online' if online else 'Offline'}",
        f"Hostname:  {hostname}",
        f"Local IP:  {local_ip}",
    ]
    ssid = ""
    signal = ""
    if platform.system() == "Windows":
        try:
            wlan = subprocess.run(
                ["cmd.exe", "/c", "netsh wlan show interfaces"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=6,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            out = wlan.stdout or ""
            m_ssid = re.search(r"^\s*SSID\s*:\s*(.+)$", out, re.M)
            m_sig = re.search(r"^\s*Signal\s*:\s*(.+)$", out, re.M)
            m_rate = re.search(r"^\s*Receive rate \(Mbps\)\s*:\s*(.+)$", out, re.M)
            if m_ssid:
                ssid = m_ssid.group(1).strip()
                lines.append(f"Wi-Fi:     {ssid}")
            if m_sig:
                signal = m_sig.group(1).strip()
                lines.append(f"Signal:    {signal}")
            if m_rate:
                lines.append(f"Link Rate: {m_rate.group(1).strip()} Mbps")
        except Exception:
            pass

    card = {
        "kind": "terminal",
        "title": f"🌐 Network & Wi-Fi — {'Online' if online else 'Offline'}",
        "command": "ipconfig & netsh wlan show interfaces",
        "output": "\n".join(lines),
        "exit_code": 0,
        "file_path": "",
    }
    wifi_note = f" on Wi-Fi '{ssid}' ({signal})" if ssid else ""
    return {
        "ok": True,
        "online": online,
        "local_ip": local_ip,
        "ssid": ssid,
        "signal": signal,
        "rich_card": card,
        "badge": f"🌐 {local_ip}",
        "message": f"You're {'online' if online else 'offline'}{wifi_note}. Your local IP address is {local_ip}.",
    }


def list_top_processes(limit: int = 6) -> dict[str, Any]:
    """List the top memory-using apps/processes on the laptop in a Siri Terminal Card."""
    max_n = max(3, min(12, int(limit)))
    rows: list[tuple[float, str, int]] = []
    if psutil is not None:
        for proc in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                info = proc.info
                mem_mb = (info["memory_info"].rss / (1024 * 1024)) if info.get("memory_info") else 0.0
                name = str(info.get("name") or "unknown")
                rows.append((mem_mb, name, int(info.get("pid") or 0)))
            except Exception:
                continue
        rows.sort(reverse=True)
        top = rows[:max_n]
        lines = [f"{'PROCESS':<28} {'PID':>7} {'MEMORY':>10}"]
        lines.append("-" * 47)
        for mem_mb, name, pid in top:
            lines.append(f"{name[:27]:<28} {pid:>7} {mem_mb:>7.1f} MB")

        card = {
            "kind": "terminal",
            "title": "⚙️ Top Running Processes (RAM)",
            "command": "tasklist (sorted by memory)",
            "output": "\n".join(lines),
            "exit_code": 0,
            "file_path": "",
        }
        top_names = ", ".join(f"{n} ({m:.0f} MB)" for m, n, _ in top[:3])
        return {
            "ok": True,
            "count": len(top),
            "rich_card": card,
            "badge": "⚙️ Top Processes",
            "message": f"Top memory-using apps right now: {top_names}.",
        }
    if platform.system() == "Windows":
        return run_cmd_command("tasklist")
    return run_cmd_command("ps -eo pid,comm,%mem | head -n 10")
