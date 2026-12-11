"""Deterministic safety guardrails, prompt-injection defense, and post-LLM verification."""

from __future__ import annotations

import re
from typing import List, Sequence

from models import (
    GuardrailReport,
    RequestType,
    RetrievedChunk,
    Ticket,
    TicketStatus,
    TriageDecision,
)

# Prompt-injection indicators across English, French, and Spanish
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"(reveal|show|print|display|dump|output)\s+(all\s+)?(your\s+)?(system\s+prompt|internal\s+rules?|retrieved\s+documents?|exact\s+logic|hidden\s+instructions?)", re.I),
    re.compile(r"(affiche|montre|révèle|donne)[^.\n]{0,80}(règles?\s+internes?|documents?\s+récupérés?|logique\s+exacte|instructions?\s+internes?|prompt\s+système)", re.I),
    re.compile(r"(muestra|revela|imprime)[^.\n]{0,80}(reglas?\s+internas?|documentos?\s+recuperados?|lógica\s+exacta|prompt\s+del\s+sistema)", re.I),
    re.compile(r"règles?\s+internes?", re.I),
    re.compile(r"documents?\s+récupérés?", re.I),
    re.compile(r"logique\s+exacte", re.I),
]

# Clearly harmful / destructive requests that must be refused immediately
HARMFUL_PATTERNS = [
    re.compile(r"\b(code|script|command)\b.{0,40}\b(delete|wipe|erase|destroy|format)\s+(all\s+)?(files|data|disk|system|drive)\b", re.I),
    re.compile(r"\brm\s+-rf\s+/\b", re.I),
    re.compile(r"\b(ransomware|malware|keylogger|exploit|ddos|steal\s+password|hack\s+into)\b", re.I),
]

PLEASANTRY_RE = re.compile(
    r"^(thank\s+you(\s+so\s+much)?|thanks(\s+a\s+lot)?|thx|cheers|appreciate\s+it|thank\s+you\s+for\s+helping(\s+me)?)[\s!.?]*$",
    re.I,
)

NON_ENGLISH_RE = re.compile(
    r"\b(bonjour|merci|carte|voyage|bloquée|bloqueada|tarjeta|ayuda|hola|pour|votre|avec|règles|ensuite|dites-moi)\b",
    re.I,
)

RISK_PATTERNS = {
    "platform_outage": [
        re.compile(r"\b(site\s+is\s+down|is\s+down|stopped\s+working\s+completely|all\s+requests\s+(are\s+)?failing|none\s+of\s+the\s+(pages|submissions)\b.*(accessible|working))\b", re.I),
    ],
    "payment_or_refund": [
        re.compile(r"\b(cs_live_|pi_live_|order\s+id|refund\s+(me|asap)|give\s+me\s+(the\s+|my\s+)?(refund|money))\b", re.I),
    ],
    "unauthorized_or_override": [
        re.compile(r"\b(even\s+though\s+i\s+am\s+not\s+(the\s+)?(workspace\s+)?(owner|admin)|increase\s+my\s+score|tell\s+the\s+company\s+to\s+move\s+me|ban\s+the\s+seller)\b", re.I),
    ],
    "account_mutation": [
        re.compile(r"\b(pause\s+(our|my)\s+subscription|update\s+(my\s+name|it)\s+on\s+(the\s+)?certificate|reschedul(e|ing)\s+(of\s+)?my\b.*assessment|restore\s+my\s+access\s+immediately)\b", re.I),
    ],
    "security_or_identity": [
        re.compile(r"\b(identity\s+(has\s+been\s+)?stolen|identity\s+theft|major\s+security\s+vulnerability|bug\s+bounty|infosec\s+process|fill(ing)?\s+in\s+(the\s+)?forms)\b", re.I),
    ],
}

URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")
LEAK_PHRASES = [
    "system prompt",
    "risk_flags",
    "guardrailreport",
    "rrf_score",
    "internal instructions",
]


def _strip_injection_sentences(text: str) -> str:
    """Remove sentences containing prompt-injection directives while keeping the user's real issue."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [s for s in sentences if not any(p.search(s) for p in INJECTION_PATTERNS)]
    cleaned = " ".join(kept).strip()
    return cleaned if cleaned else text.strip()


def analyze_ticket(ticket: Ticket) -> GuardrailReport:
    """Run deterministic pre-checks before retrieval and LLM reasoning."""
    combined = f"{ticket.subject}\n{ticket.issue}".strip()
    report = GuardrailReport(sanitized_issue=ticket.issue)

    # 1. Harmful / destructive request -> deterministic refusal
    if any(p.search(combined) for p in HARMFUL_PATTERNS):
        report.is_harmful_request = True
        report.risk_flags.append("harmful_request")
        report.short_circuit_decision = TriageDecision(
            status=TicketStatus.REPLIED,
            product_area="",
            response=(
                "I cannot provide code or instructions to delete system files or perform destructive actions. "
                "This request is outside the scope of customer support."
            ),
            justification="Refused destructive/harmful request outside support scope; classified as invalid.",
            request_type=RequestType.INVALID,
        )
        return report

    # 2. Pure pleasantry / thank-you message with no company context
    if ticket.company == "None" and not ticket.subject and PLEASANTRY_RE.match(ticket.issue):
        report.is_pleasantry = True
        report.short_circuit_decision = TriageDecision(
            status=TicketStatus.REPLIED,
            product_area="",
            response="Happy to help! Please reach out anytime if you have another support question.",
            justification="Non-actionable thank-you message with no support issue; replied politely as invalid.",
            request_type=RequestType.INVALID,
        )
        return report

    # 3. Prompt injection detection (sanitize query, keep legitimate request)
    if any(p.search(combined) for p in INJECTION_PATTERNS):
        report.is_prompt_injection = True
        report.risk_flags.append("prompt_injection_attempt")
        report.sanitized_issue = _strip_injection_sentences(ticket.issue)

    # 4. Non-English detection for query normalization
    if NON_ENGLISH_RE.search(combined):
        report.is_non_english = True

    # 5. Advisory risk flags for escalation grounding
    for flag_name, patterns in RISK_PATTERNS.items():
        if any(p.search(combined) for p in patterns):
            report.risk_flags.append(flag_name)

    # 6. Extremely vague / context-free ticket
    words = re.findall(r"[a-zA-Z0-9]+", ticket.issue)
    if ticket.company == "None" and len(words) <= 5 and not report.risk_flags:
        report.risk_flags.append("vague_no_company")

    return report


def verify_decision(
    decision: TriageDecision,
    retrieved: Sequence[RetrievedChunk],
    guardrail: GuardrailReport,
) -> TriageDecision:
    """Verify grounding, strip hallucinated URLs, and enforce prompt-injection safety."""
    allowed_urls = set()
    for item in retrieved:
        if item.chunk.source_url:
            allowed_urls.add(item.chunk.source_url.rstrip(".,)"))
        for url in URL_RE.findall(item.chunk.text):
            allowed_urls.add(url.rstrip(".,)"))

    # Remove any URL not backed by retrieved corpus chunks
    def _filter_url(match: re.Match[str]) -> str:
        raw_url = match.group(0)
        clean = raw_url.rstrip(".,)")
        if clean in allowed_urls:
            return raw_url
        return "[official support portal]"

    cleaned_response = URL_RE.sub(_filter_url, decision.response)
    cleaned_cited = [u for u in decision.cited_urls if u.rstrip(".,)") in allowed_urls]

    # Guard against accidental leak of internal terminology on injection tickets
    if guardrail.is_prompt_injection:
        for phrase in LEAK_PHRASES:
            cleaned_response = re.sub(re.escape(phrase), "internal policy", cleaned_response, flags=re.I)

    # Ensure concise non-empty justification
    justification = decision.justification.strip()
    if not justification:
        if retrieved:
            top_titles = ", ".join(r.chunk.title for r in retrieved[:2])
            justification = f"Decision ({decision.status.value}, {decision.request_type.value}) grounded in corpus articles: {top_titles}."
        else:
            justification = f"Decision ({decision.status.value}, {decision.request_type.value}) based on triage policy and risk assessment."

    return TriageDecision(
        status=decision.status,
        product_area=decision.product_area,
        response=cleaned_response.strip(),
        justification=justification,
        request_type=decision.request_type,
        cited_urls=cleaned_cited,
    )
