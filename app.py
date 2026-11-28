"""CrowdSuraksha - Main Streamlit Application."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import tempfile
import time

import cv2
import streamlit as st

from detector import PeopleDetector
from email_alerts import (
    DEFAULT_ALERT_STATUSES,
    CrowdAlertContext,
    CrowdAlertManager,
    EmailConfig,
    encode_frame_to_jpeg,
    load_default_email_config,
    send_crowd_alert,
    send_test_email,
    validate_email_config,
)

st.set_page_config(
    page_title="CrowdSuraksha",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-header {font-size: 2.5rem;font-weight: 300;color: #1f77b4;margin-bottom: 1rem;text-align: center;}
    .sub-header {font-size: 1.2rem;color: #666;text-align: center;margin-bottom: 2rem;}
    .status-low {color: #28a745;font-weight: bold;}
    .status-medium {color: #ffc107;font-weight: bold;}
    .status-high {color: #dc3545;font-weight: bold;}
    .stFileUploader > div > div {border: 2dashed #1f77b4;border-radius: 0.5rem;}
    .stButton > button {background: #1f77b4;color: white;border-radius: 0.5rem;border: none;padding: 0.5rem 1rem;font-weight: 500;}
    .stButton > button:hover {background: #0d6efd;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _status_color(status):
    """Return a hex color for a given crowd status."""
    return {"LOW": "#28a745", "MEDIUM": "#ffc107", "HIGH": "#dc3545"}.get(status, "#333333")


def _status_icon(status):
    """Return an emoji indicator for a given crowd status."""
    return {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🔴"}.get(status, "⚪")


def _safe_get_secrets():
    """Return Streamlit secrets mapping if configured, otherwise None."""
    try:
        return st.secrets
    except Exception:
        return None


def _render_email_alert_sidebar():
    """Render sidebar controls for MEDIUM / HIGH crowd admin email alerts."""
    defaults = load_default_email_config(secrets=_safe_get_secrets())
    has_preconfigured_smtp = bool(defaults["smtp_user"] and defaults["smtp_password"])

    st.sidebar.subheader("Admin Email Alerts")
    enable_alerts = st.sidebar.checkbox(
        "Send email when crowd is MEDIUM or HIGH",
        value=True,
        help="Automatically email the admin when detected crowd status is MEDIUM or HIGH.",
    )

    admin_email = defaults["admin_email"]
    alert_statuses = list(DEFAULT_ALERT_STATUSES)
    cooldown_seconds = defaults["cooldown_seconds"]
    attach_snapshot = True
    smtp_host = defaults["smtp_host"]
    smtp_port = defaults["smtp_port"]
    smtp_user = defaults["smtp_user"]
    smtp_password = defaults["smtp_password"]
    sender_email = defaults["sender_email"]
    use_ssl = defaults["use_ssl"]

    if enable_alerts:
        admin_email = st.sidebar.text_input(
            "Admin Email",
            value=defaults["admin_email"],
            placeholder="siddharthmishra872185@gmail.com",
            help="Comma-separated if notifying multiple admins.",
        )
        alert_statuses = st.sidebar.multiselect(
            "Alert on Crowd Status",
            options=["MEDIUM", "HIGH"],
            default=list(DEFAULT_ALERT_STATUSES),
            help="Select which crowd levels trigger an email alert.",
        )
        cooldown_seconds = st.sidebar.number_input(
            "Alert Cooldown (seconds)",
            min_value=0,
            max_value=3600,
            value=defaults["cooldown_seconds"],
            help="Minimum wait between consecutive alert emails.",
        )
        attach_snapshot = st.sidebar.checkbox(
            "Attach annotated frame snapshot",
            value=True,
        )

        with st.sidebar.expander("SMTP Settings", expanded=not has_preconfigured_smtp):
            smtp_host = st.text_input("SMTP Server", value=defaults["smtp_host"])
            smtp_port = int(
                st.number_input(
                    "SMTP Port",
                    min_value=1,
                    max_value=65535,
                    value=defaults["smtp_port"],
                )
            )
            smtp_user = st.text_input(
                "SMTP Username / Sender",
                value=defaults["smtp_user"],
                placeholder="alerts@gmail.com",
            )
            smtp_password = st.text_input(
                "SMTP Password / App Password",
                value=defaults["smtp_password"],
                type="password",
            )
            sender_email = st.text_input(
                "From Email (optional)",
                value=defaults["sender_email"],
                placeholder="Defaults to SMTP Username",
            )
            use_ssl = st.checkbox(
                "Use SSL (Port 465)",
                value=defaults["use_ssl"] or smtp_port == 465,
            )

        email_config = EmailConfig(
            admin_email=admin_email,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_user=smtp_user,
            smtp_password=smtp_password,
            sender_email=sender_email,
            use_ssl=use_ssl,
        )

        if st.sidebar.button("Send Test Email"):
            is_valid, err_msg = validate_email_config(email_config)
            if not is_valid:
                st.sidebar.error(err_msg)
            else:
                try:
                    with st.spinner("Sending test email..."):
                        send_test_email(email_config)
                    st.sidebar.success(f"Test email sent to {email_config.admin_email}")
                except Exception as exc:
                    st.sidebar.error(f"Failed to send test email: {exc}")
    else:
        email_config = EmailConfig(
            admin_email=admin_email,
            smtp_host=smtp_host,
            smtp_port=smtp_port,
            smtp_user=smtp_user,
            smtp_password=smtp_password,
            sender_email=sender_email,
            use_ssl=use_ssl,
        )

    return (
        enable_alerts,
        email_config,
        int(cooldown_seconds),
        attach_snapshot,
        set(alert_statuses),
    )


def _drain_alert_futures(pending_alerts, alert_placeholder, wait=False):
    """Collect finished email futures and update the UI status banner.

    Returns:
        tuple: (remaining_pending_list, newly_sent_count, newly_failed_count)
    """
    remaining = []
    sent_count = 0
    failed_count = 0

    for future, frame_num, count, status in pending_alerts:
        if wait or future.done():
            try:
                future.result()
                sent_count += 1
                alert_placeholder.success(
                    f"{status} crowd email alert sent (Frame {frame_num}: {count} people detected)."
                )
            except Exception as exc:
                failed_count += 1
                alert_placeholder.error(
                    f"Failed to send {status} crowd email alert (Frame {frame_num}): {exc}"
                )
        else:
            remaining.append((future, frame_num, count, status))

    return remaining, sent_count, failed_count


def render_results(placeholder, history):
    """Render the detection result history, newest at top, inside a fixed-height scrollable container.

    Args:
        placeholder: The Streamlit placeholder to render into (replaces content, no downward growth).
        history: List of tuples (person_count, crowd_status, safety_alert), newest first.
    """
    cards = []
    for idx, (count, status, alert) in enumerate(history):
        latest_tag = (
            '<span style="background:#1f77b4;color:#fff;font-size:0.7rem;padding:2px 8px;'
            'border-radius:10px;margin-left:6px;">LATEST</span>'
        ) if idx == 0 else ""
        color = _status_color(status)
        cards.append(
            f'<div style="border:1px solid #e3e6e8;border-radius:8px;padding:8px 12px;margin:6px 0;background:#f8f9fa;">'
            f'<div style="font-weight:600;">People Detected: <span style="color:#1f77b4;">{count}</span></div>'
            f'<div style="font-weight:600;">Crowd Status: <span style="color:{color};">{status}</span>{latest_tag}</div>'
            f'<div style="font-weight:600;">Safety Status: <span>{alert}</span></div>'
            f'</div>'
        )
    html = (
        '<div style="max-height:460px;overflow-y:auto;border:1px solid #dee2e6;border-radius:8px;'
        'padding:8px;background:#ffffff;">'
        + "".join(cards)
        + '</div>'
    )
    placeholder.markdown(html, unsafe_allow_html=True)


def main():
    st.markdown('<p class="main-header">CrowdSuraksha</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered crowd monitoring and safety analysis</p>', unsafe_allow_html=True)
    st.sidebar.title("Settings")
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
    st.sidebar.subheader("Crowd Density Thresholds")
    low_threshold = st.sidebar.number_input("Low Threshold", 0, 100, 10)
    high_threshold = st.sidebar.number_input("High Threshold", 1, 200, 50)
    if low_threshold >= high_threshold:
        high_threshold = low_threshold + 1

    enable_email_alerts, email_config, alert_cooldown, attach_snapshot, alert_statuses = (
        _render_email_alert_sidebar()
    )

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.subheader("Upload Video")
        uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "avi", "mov", "mkv"])
    with col_right:
        st.subheader("About")
        st.markdown("""**CrowdSuraksha** uses computer vision and AI to detect people in videos, classify crowd density status, and send automated safety alerts.""")

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_video_path = tmp_file.name
        detector = PeopleDetector(model_name="yolov8s.pt", confidence_threshold=confidence_threshold)
        progress_bar = st.progress(0)
        alert_status_placeholder = st.empty()
        if enable_email_alerts:
            if not alert_statuses:
                alert_status_placeholder.warning(
                    "Email alerts are enabled, but no crowd level is selected. "
                    "Open the sidebar (`>>` top-left) under **Admin Email Alerts** and select MEDIUM and/or HIGH."
                )
            else:
                cfg_valid, cfg_err = validate_email_config(email_config)
                if not cfg_valid:
                    alert_status_placeholder.warning(
                        f"Email alert setup incomplete: {cfg_err} "
                        "Open the sidebar (`>>` top-left) → **Admin Email Alerts → SMTP Settings** "
                        "to enter your sender email and App Password, or configure `.env` / `.streamlit/secrets.toml`."
                    )
        frame_placeholder = st.empty()
        results_placeholder = st.empty()
        results_history = []
        if st.button("Start Analysis", type="primary"):
            cap = cv2.VideoCapture(tmp_video_path)
            if not cap.isOpened():
                st.error("Could not open video file.")
                return

            alert_manager = None
            if enable_email_alerts and alert_statuses:
                is_valid, err_msg = validate_email_config(email_config)
                if is_valid:
                    alert_manager = CrowdAlertManager(
                        email_config, cooldown_seconds=alert_cooldown
                    )
                else:
                    alert_status_placeholder.warning(
                        f"Email alerts disabled for this run: {err_msg} "
                        "Configure SMTP in the sidebar (`>>` top-left) or in `.env` / `.streamlit/secrets.toml`."
                    )
            elif enable_email_alerts and not alert_statuses:
                alert_status_placeholder.warning(
                    "Email alerts disabled for this run: select at least one crowd status (MEDIUM or HIGH)."
                )

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            st.info(f"Video: {total_frames} frames, ~{fps:.1f} FPS")
            frame_count = 0
            start_time = time.time()
            pending_alerts = []
            alerts_sent = 0
            alerts_failed = 0

            with ThreadPoolExecutor(max_workers=1) as alert_executor:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    annotated_frame, person_count, _detections = detector.detect(frame)
                    crowd_status = detector.get_crowd_status(
                        person_count, low_threshold, high_threshold
                    )
                    alert_color = _status_icon(crowd_status)
                    frame_count += 1

                    if (
                        crowd_status in alert_statuses
                        and alert_manager is not None
                        and alert_manager.reserve_slot()
                    ):
                        snapshot_bytes = (
                            encode_frame_to_jpeg(annotated_frame)
                            if attach_snapshot
                            else None
                        )
                        alert_ctx = CrowdAlertContext(
                            person_count=person_count,
                            high_threshold=high_threshold,
                            crowd_status=crowd_status,
                            low_threshold=low_threshold,
                            video_name=uploaded_file.name,
                            frame_number=frame_count,
                            video_timestamp_sec=frame_count / fps,
                            detected_at=datetime.now(),
                            snapshot_jpeg=snapshot_bytes,
                        )
                        future = alert_executor.submit(
                            send_crowd_alert, email_config, alert_ctx
                        )
                        pending_alerts.append(
                            (future, frame_count, person_count, crowd_status)
                        )
                        alert_status_placeholder.info(
                            f"{crowd_status} crowd detected ({person_count} people). "
                            f"Sending alert email to {email_config.admin_email}..."
                        )

                    pending_alerts, sent_now, failed_now = _drain_alert_futures(
                        pending_alerts, alert_status_placeholder, wait=False
                    )
                    alerts_sent += sent_now
                    alerts_failed += failed_now

                    # Prepend newest result to history (most recent at top)
                    results_history.insert(0, (person_count, crowd_status, alert_color))
                    if len(results_history) > 20:
                        results_history.pop()
                    render_results(results_placeholder, results_history)
                    progress = min(frame_count / max(total_frames, 1), 1.0)
                    progress_bar.progress(progress)
                    # Resize frame proportionally for display (never crop, preserve aspect ratio)
                    h, w = annotated_frame.shape[:2]
                    max_display_width = 960
                    max_display_height = 600
                    scale = min(max_display_width / w, max_display_height / h, 1.0)
                    if scale < 1.0:
                        new_w = int(w * scale)
                        new_h = int(h * scale)
                        display_frame = cv2.resize(annotated_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    else:
                        display_frame = annotated_frame
                    rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb_frame, channels="RGB")

                cap.release()
                if pending_alerts:
                    _, sent_now, failed_now = _drain_alert_futures(
                        pending_alerts, alert_status_placeholder, wait=True
                    )
                    alerts_sent += sent_now
                    alerts_failed += failed_now

            elapsed = time.time() - start_time
            st.success(f"Processing complete! {frame_count} frames in {elapsed:.1f}s ({frame_count/max(elapsed,0.01):.1f} FPS)")
            if alerts_sent or alerts_failed:
                st.info(
                    f"Email Alert Summary: {alerts_sent} sent, {alerts_failed} failed "
                    f"(recipient: {email_config.admin_email})."
                )
    else:
        st.info("Please upload a video file to begin the analysis")

if __name__ == "__main__":
    main()
