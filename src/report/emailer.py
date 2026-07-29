"""Email delivery of the final report (PDF attachment + text summary).

SMTP is configured via .env (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD,
SMTP_FROM, SMTP_USE_TLS). When unset, is_email_configured() returns False and the
UI shows a friendly "configure SMTP" hint instead of a send button that can't work.
"""
import logging
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

from src.config import (
    SMTP_FROM,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USE_TLS,
    SMTP_USER,
)

logger = logging.getLogger(__name__)


def is_email_configured() -> bool:
    """True when enough SMTP settings are present to attempt a send."""
    return bool(SMTP_HOST and SMTP_FROM)


def send_report(
    to_email: str,
    subject: str,
    body: str,
    pdf_path: str | None = None,
) -> dict[str, bool | str | None]:
    """
    Send the report summary (and optionally the PDF) to an email address.

    Returns:
        {success, error} — never raises.
    """
    if not is_email_configured():
        return {
            "success": False,
            "error": "Envoi e-mail non configuré : renseigne SMTP_HOST / SMTP_FROM / "
                     "SMTP_USER / SMTP_PASSWORD dans projet/.env.",
        }
    if not to_email or "@" not in to_email:
        return {"success": False, "error": f"Adresse e-mail invalide : {to_email!r}"}

    try:
        msg = EmailMessage()
        msg["From"] = SMTP_FROM
        msg["To"] = to_email
        msg["Subject"] = subject
        msg.set_content(body)

        if pdf_path and Path(pdf_path).exists():
            msg.add_attachment(
                Path(pdf_path).read_bytes(),
                maintype="application",
                subtype="pdf",
                filename=Path(pdf_path).name,
            )

        # Gmail shows app passwords as "abcd efgh ijkl mnop" — strip spaces so pasting
        # it verbatim still works (a very common cause of "authentication failed").
        password = (SMTP_PASSWORD or "").replace(" ", "")

        context = ssl.create_default_context()
        if SMTP_USE_TLS:
            with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
                server.starttls(context=context)
                if SMTP_USER:
                    server.login(SMTP_USER, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=30, context=context) as server:
                if SMTP_USER:
                    server.login(SMTP_USER, password)
                server.send_message(msg)

        logger.info(f"Report emailed to {to_email}")
        return {"success": True, "error": None}

    except Exception as e:
        error_msg = f"Échec de l'envoi e-mail : {e}"
        logger.error(error_msg)
        return {"success": False, "error": error_msg}


def build_summary(question: str, session_report: str, coverage: float, n_papers: int) -> str:
    """Build a concise plain-text email body summarizing the research session."""
    # Take the first substantial section of the report as the executive gist.
    gist = ""
    for block in (session_report or "").split("\n\n"):
        b = block.strip()
        if b and not b.startswith("#") and not b.startswith("*") and not b.startswith("|"):
            gist = b
            break
    gist = gist[:1200]
    return (
        f"Bonjour,\n\n"
        f"Voici la synthèse de la recherche DeepScholar sur :\n« {question} »\n\n"
        f"Couverture finale du corpus : {coverage:.0%}\n"
        f"Papiers analysés : {n_papers}\n\n"
        f"Résumé :\n{gist}\n\n"
        f"Le rapport complet (PDF) est en pièce jointe.\n\n"
        f"— DeepScholar"
    )
