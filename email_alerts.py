"""
email_alerts.py - Admin email notification module for CrowdSuraksha.

Sends SMTP email alerts (with optional annotated frame snapshots) when the
detected crowd density reaches the HIGH threshold, with configurable cooldown
to prevent alert flooding across consecutive video frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
from html import escape
import os
from pathlib import Path
import re
import smtplib
import ssl
import time
from typing import Any, Mapping, Optional

import cv2

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
DEFAULT_ADMIN_EMAIL = "siddharthmishra872185@gmail.com"
DEFAULT_ALERT_STATUSES = ("MEDIUM", "HIGH")


@dataclass(frozen=True)
class EmailConfig:
    """SMTP and recipient configuration for admin email alerts."""

    admin_email: str
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    sender_email: str = ""
    use_ssl: bool = False
    timeout: float = 15.0

    @property
    def effective_sender(self) -> str:
        """Return the sender address, falling back to smtp_user."""
        return (self.sender_email or self.smtp_user).strip()

    @property
    def recipients(self) -> list[str]:
        """Return parsed recipient email addresses."""
        return parse_recipient_emails(self.admin_email)


@dataclass(frozen=True)
class CrowdAlertContext:
    """Details describing a crowd density alert event (MEDIUM or HIGH)."""

    person_count: int
    high_threshold: int
    crowd_status: str = "HIGH"
    low_threshold: int = 10
    video_name: str = "Uploaded Video"
    frame_number: int = 0
    video_timestamp_sec: float = 0.0
    detected_at: Optional[datetime] = None
    snapshot_jpeg: Optional[bytes] = None


def parse_recipient_emails(raw_emails: str) -> list[str]:
    """Split comma- or semicolon-separated email addresses into a clean list."""
    if not raw_emails:
        return []
    parts = re.split(r"[,;]+", raw_emails)
    return [part.strip() for part in parts if part.strip()]


def is_valid_email(email: str) -> bool:
    """Return True if *email* matches a basic valid email format."""
    return bool(email and EMAIL_PATTERN.match(email.strip()))


def validate_email_config(config: EmailConfig) -> tuple[bool, str]:
    """Validate SMTP and recipient settings.

    Returns:
        (is_valid, error_message) where error_message is empty when valid.
    """
    recipients = config.recipients
    if not recipients:
        return False, "Admin email address is required."
    invalid = [addr for addr in recipients if not is_valid_email(addr)]
    if invalid:
        return False, f"Invalid admin email address: {', '.join(invalid)}"

    if not config.smtp_host.strip():
        return False, "SMTP server host is required."

    if not (1 <= int(config.smtp_port) <= 65535):
        return False, "SMTP port must be between 1 and 65535."

    sender = config.effective_sender
    if not sender:
        return False, "Sender email (or SMTP username) is required."
    if not is_valid_email(sender):
        return False, f"Invalid sender email address: {sender}"

    has_user = bool(config.smtp_user.strip())
    has_password = bool(config.smtp_password)
    if has_user != has_password:
        return False, "Both SMTP username and password are required for authenticated SMTP."

    return True, ""


def _read_config_value(
    keys: tuple[str, ...],
    secrets: Optional[Mapping[str, Any]],
    environ: Mapping[str, str],
    default: Any = "",
) -> Any:
    """Look up a config value from Streamlit secrets ([email] then root) or env vars."""
    if secrets is not None:
        try:
            email_section = secrets.get("email") if hasattr(secrets, "get") else None
            if isinstance(email_section, Mapping):
                for key in keys:
                    lower_key = key.lower()
                    if lower_key in email_section and email_section[lower_key] not in (None, ""):
                        return email_section[lower_key]
            for key in keys:
                lower_key = key.lower()
                if hasattr(secrets, "__contains__") and lower_key in secrets:
                    val = secrets[lower_key]
                    if val not in (None, ""):
                        return val
        except Exception:
            # Accessing st.secrets raises if no secrets.toml exists locally.
            pass

    for key in keys:
        val = environ.get(key)
        if val not in (None, ""):
            return val

    return default


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _parse_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _load_dotenv_vars(dotenv_path: Optional[Path] = None) -> dict[str, str]:
    """Read key=value pairs from a local .env file if present."""
    path = dotenv_path or (Path(__file__).resolve().parent / ".env")
    if not path.is_file():
        return {}

    parsed: dict[str, str] = {}
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[7:].strip()
            val = val.strip().strip('"').strip("'")
            if key:
                parsed[key] = val
    except OSError:
        return {}
    return parsed


def load_default_email_config(
    secrets: Optional[Mapping[str, Any]] = None,
    environ: Optional[Mapping[str, str]] = None,
    dotenv_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Load default email alert settings from secrets, env vars, or .env."""
    if environ is not None:
        env: Mapping[str, str] = environ
    else:
        merged = _load_dotenv_vars(dotenv_path)
        merged.update(os.environ)
        env = merged

    smtp_port = _parse_int(
        _read_config_value(
            ("CROWDSURAKSHA_SMTP_PORT", "CROWDVISION_SMTP_PORT", "SMTP_PORT"),
            secrets,
            env,
            587,
        ),
        587,
    )
    use_ssl_raw = _read_config_value(
        (
            "CROWDSURAKSHA_SMTP_USE_SSL",
            "CROWDVISION_SMTP_USE_SSL",
            "SMTP_USE_SSL",
            "USE_SSL",
        ),
        secrets,
        env,
        smtp_port == 465,
    )
    cooldown = _parse_int(
        _read_config_value(
            ("CROWDSURAKSHA_ALERT_COOLDOWN", "CROWDVISION_ALERT_COOLDOWN", "ALERT_COOLDOWN"),
            secrets,
            env,
            60,
        ),
        60,
    )

    return {
        "admin_email": str(
            _read_config_value(
                ("CROWDSURAKSHA_ADMIN_EMAIL", "CROWDVISION_ADMIN_EMAIL", "ADMIN_EMAIL"),
                secrets,
                env,
                DEFAULT_ADMIN_EMAIL,
            )
        ).strip(),
        "smtp_host": str(
            _read_config_value(
                ("CROWDSURAKSHA_SMTP_HOST", "CROWDVISION_SMTP_HOST", "SMTP_HOST"),
                secrets,
                env,
                "smtp.gmail.com",
            )
        ).strip(),
        "smtp_port": max(1, min(65535, smtp_port)),
        "smtp_user": str(
            _read_config_value(
                ("CROWDSURAKSHA_SMTP_USER", "CROWDVISION_SMTP_USER", "SMTP_USER"),
                secrets,
                env,
                "",
            )
        ).strip(),
        "smtp_password": str(
            _read_config_value(
                (
                    "CROWDSURAKSHA_SMTP_PASSWORD",
                    "CROWDVISION_SMTP_PASSWORD",
                    "SMTP_PASSWORD",
                ),
                secrets,
                env,
                "",
            )
        ),
        "sender_email": str(
            _read_config_value(
                ("CROWDSURAKSHA_SENDER_EMAIL", "CROWDVISION_SENDER_EMAIL", "SENDER_EMAIL"),
                secrets,
                env,
                "",
            )
        ).strip(),
        "use_ssl": _parse_bool(use_ssl_raw, default=(smtp_port == 465)),
        "cooldown_seconds": max(0, min(3600, cooldown)),
    }


def encode_frame_to_jpeg(frame: Any, quality: int = 85) -> Optional[bytes]:
    """Encode an OpenCV BGR image array as JPEG bytes for email attachment."""
    if frame is None:
        return None
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buffer.tobytes()


def build_crowd_alert_email(config: EmailConfig, context: CrowdAlertContext) -> EmailMessage:
    """Create an EmailMessage notifying the admin of a MEDIUM or HIGH crowd density event."""
    detected_at = context.detected_at or datetime.now()
    timestamp_str = detected_at.strftime("%Y-%m-%d %H:%M:%S")
    video_time_str = f"{context.video_timestamp_sec:.1f}s"
    status = context.crowd_status.strip().upper() or "HIGH"
    is_high = status == "HIGH"
    accent_color = "#dc3545" if is_high else "#d39e00"
    border_color = "#f5c2c7" if is_high else "#ffe69c"

    msg = EmailMessage()
    msg["Subject"] = (
        f"[CrowdSuraksha] {status} Crowd Alert: {context.person_count} people detected"
    )
    msg["From"] = config.effective_sender
    msg["To"] = ", ".join(config.recipients)

    plain_body = (
        f"CrowdSuraksha - {status} Crowd Density Alert\n"
        "========================================\n\n"
        f"Crowd Status   : {status}\n"
        f"People Detected: {context.person_count}\n"
        f"Low Threshold  : {context.low_threshold}\n"
        f"High Threshold : {context.high_threshold}\n"
        f"Video Source   : {context.video_name}\n"
        f"Frame Number   : {context.frame_number}\n"
        f"Video Position : {video_time_str}\n"
        f"Alert Time     : {timestamp_str}\n\n"
        "Please review the monitored area and take appropriate crowd-safety action.\n"
    )
    msg.set_content(plain_body)

    html_body = f"""\
<html>
  <body style="font-family: Arial, sans-serif; color: #222; line-height: 1.5;">
    <div style="max-width: 560px; border: 1px solid {border_color}; border-radius: 8px; overflow: hidden;">
      <div style="background: {accent_color}; color: #ffffff; padding: 14px 18px;">
        <h2 style="margin: 0; font-size: 18px;">CrowdSuraksha — {escape(status)} Crowd Alert</h2>
      </div>
      <div style="padding: 16px 18px; background: #ffffff;">
        <p style="margin-top: 0;">
          Crowd density has reached the <strong>{escape(status)}</strong> level and requires attention.
        </p>
        <table style="width: 100%; border-collapse: collapse; font-size: 14px;">
          <tr>
            <td style="padding: 6px 0; color: #555;"><strong>Crowd Status</strong></td>
            <td style="padding: 6px 0; color: {accent_color}; font-weight: bold;">{escape(status)}</td>
          </tr>
          <tr>
            <td style="padding: 6px 0; color: #555;"><strong>People Detected</strong></td>
            <td style="padding: 6px 0; color: {accent_color}; font-weight: bold;">{context.person_count}</td>
          </tr>
          <tr>
            <td style="padding: 6px 0; color: #555;"><strong>Low / High Threshold</strong></td>
            <td style="padding: 6px 0;">{context.low_threshold} / {context.high_threshold}</td>
          </tr>
          <tr>
            <td style="padding: 6px 0; color: #555;"><strong>Video Source</strong></td>
            <td style="padding: 6px 0;">{escape(context.video_name)}</td>
          </tr>
          <tr>
            <td style="padding: 6px 0; color: #555;"><strong>Frame / Position</strong></td>
            <td style="padding: 6px 0;">Frame {context.frame_number} ({video_time_str})</td>
          </tr>
          <tr>
            <td style="padding: 6px 0; color: #555;"><strong>Alert Time</strong></td>
            <td style="padding: 6px 0;">{escape(timestamp_str)}</td>
          </tr>
        </table>
      </div>
    </div>
  </body>
</html>
"""
    msg.add_alternative(html_body, subtype="html")

    if context.snapshot_jpeg:
        filename = f"{status.lower()}_crowd_frame_{context.frame_number}.jpg"
        msg.add_attachment(
            context.snapshot_jpeg,
            maintype="image",
            subtype="jpeg",
            filename=filename,
        )

    return msg


def build_high_crowd_email(config: EmailConfig, context: CrowdAlertContext) -> EmailMessage:
    """Backward-compatible wrapper for building a crowd alert email."""
    return build_crowd_alert_email(config, context)


def build_test_email(config: EmailConfig) -> EmailMessage:
    """Create a test EmailMessage to verify SMTP configuration."""
    msg = EmailMessage()
    msg["Subject"] = "[CrowdSuraksha] Test Email Alert Configuration"
    msg["From"] = config.effective_sender
    msg["To"] = ", ".join(config.recipients)
    msg.set_content(
        "This is a test notification from CrowdSuraksha.\n\n"
        "Your admin email alert settings are configured correctly. "
        "You will receive an alert whenever detected crowd density is MEDIUM or HIGH.\n"
    )
    return msg


def _normalize_smtp_password(smtp_host: str, password: str) -> str:
    """Strip spaces when a 16-letter Gmail App Password is pasted in grouped form."""
    if "gmail.com" in smtp_host.lower() and re.fullmatch(
        r"[a-zA-Z]{4}(?:\s+[a-zA-Z]{4}){3}", password.strip()
    ):
        return re.sub(r"\s+", "", password)
    return password


def send_email_message(config: EmailConfig, message: EmailMessage) -> None:
    """Validate configuration and deliver *message* via SMTP."""
    is_valid, error_msg = validate_email_config(config)
    if not is_valid:
        raise ValueError(error_msg)

    ssl_context = ssl.create_default_context()
    host = config.smtp_host.strip()
    port = int(config.smtp_port)
    use_ssl = config.use_ssl or port == 465
    password = _normalize_smtp_password(host, config.smtp_password)

    try:
        if use_ssl:
            with smtplib.SMTP_SSL(
                host,
                port,
                timeout=config.timeout,
                context=ssl_context,
            ) as server:
                if config.smtp_user.strip() and password:
                    server.login(config.smtp_user.strip(), password)
                server.send_message(message)
            return

        with smtplib.SMTP(
            host,
            port,
            timeout=config.timeout,
        ) as server:
            server.ehlo()
            if server.has_extn("starttls"):
                server.starttls(context=ssl_context)
                server.ehlo()
            if config.smtp_user.strip() and password:
                server.login(config.smtp_user.strip(), password)
            server.send_message(message)
    except smtplib.SMTPServerDisconnected as exc:
        raise ConnectionError(
            f"{exc}. Verify SMTP Port vs 'Use SSL' (use 587 with SSL unchecked, or 465 with SSL checked) "
            f"and ensure your network/antivirus is not blocking port {port}."
        ) from exc


def send_crowd_alert(config: EmailConfig, context: CrowdAlertContext) -> None:
    """Build and send a MEDIUM or HIGH crowd alert email."""
    message = build_crowd_alert_email(config, context)
    send_email_message(config, message)


def send_high_crowd_alert(config: EmailConfig, context: CrowdAlertContext) -> None:
    """Backward-compatible wrapper for sending a crowd alert email."""
    send_crowd_alert(config, context)


def send_test_email(config: EmailConfig) -> None:
    """Build and send a configuration test email."""
    message = build_test_email(config)
    send_email_message(config, message)


class CrowdAlertManager:
    """Manages cooldown state so high-crowd email alerts are not sent every frame."""

    def __init__(self, config: EmailConfig, cooldown_seconds: float = 60.0) -> None:
        self.config = config
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.last_triggered_at: Optional[float] = None
        self.alerts_triggered: int = 0

    def should_send(self, now: Optional[float] = None) -> bool:
        """Return True if no alert was sent within the cooldown window."""
        current = time.monotonic() if now is None else now
        if self.last_triggered_at is None:
            return True
        return (current - self.last_triggered_at) >= self.cooldown_seconds

    def reserve_slot(self, now: Optional[float] = None) -> bool:
        """Atomically check cooldown and mark an alert as triggered if allowed."""
        current = time.monotonic() if now is None else now
        if not self.should_send(current):
            return False
        self.last_triggered_at = current
        self.alerts_triggered += 1
        return True
