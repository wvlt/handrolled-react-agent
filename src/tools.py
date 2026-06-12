"""Claims tools (fake implementations) + registry.

Each tool's **description** is the contract the model selects on, so they're written to be
unambiguous and non-overlapping (e.g. claim details vs. the assignee are separate tools).
The function bodies return canned data so the loop has something to run against — swap for
real integrations as needed.

Canned dataset (enough to exercise both action paths):
  - claim "12345": has an assigned person  -> exercises transfer_call
  - claim "67890": NO assigned person      -> exercises raise_a_ticket_no_assigned
"""

from __future__ import annotations

# --- fake data -------------------------------------------------------------

_CLAIMS = {
    "12345": {"claim_dates": "raised 2025-05-24", "claim_totals": 4200, "recorded_status": "PENDING"},
    "67890": {"claim_dates": "raised 2025-06-01", "claim_totals": 980, "recorded_status": "OPEN"},
}
_ASSIGNEES = {"12345": "Dana Lee (adjuster)", "67890": None}
_PHONE_TO_CLAIMS = {"0400111222": ["12345", "67890"]}


# --- the 5 tools (the docstring is the contract the model selects on) -------

def get_claim_details(claim_id: str) -> dict:
    """Retrieve the full record of one specific claim by its ID. Use when the customer
    references a known claim and you need its details and recorded status. Returns claim
    details and status ONLY (not the assigned person)."""
    if claim_id not in _CLAIMS:
        return {"error": f"no claim with id {claim_id}"}
    return _CLAIMS[claim_id]


def find_claims(customer_phone_number: str) -> list:
    """Search for a customer's claims when you do NOT have a specific claim ID. Returns
    summaries of all the customer's claims; each summary includes its claim_id."""
    ids = _PHONE_TO_CLAIMS.get(customer_phone_number, [])
    return [{"claim_id": cid, "recorded_status": _CLAIMS[cid]["recorded_status"]} for cid in ids]


def get_assigned_person(claim_id: str) -> dict:
    """Find the person assigned to a specific claim, by claim ID. Use only to get the
    assignee (assignment lives in a separate system); does not return claim details.
    Returns {"assigned_person": None} when no one is assigned."""
    return {"assigned_person": _ASSIGNEES.get(claim_id)}


def transfer_call(assigned_person: str, client_consent: bool) -> dict:
    """Transfer the live phone call to the assigned person. Requires an assignee and the
    client's consent. (ACTION: has a real-world side effect.)"""
    if not assigned_person:
        return {"status": "failed", "reason": "no assigned_person to transfer to"}
    if not client_consent:
        return {"status": "failed", "reason": "no client consent"}
    return {"status": "connected", "to": assigned_person}


def raise_a_ticket_no_assigned(claim_id: str) -> dict:
    """Raise a follow-up ticket for a claim that has no assigned person, by claim ID.
    Returns a ticket_id. (ACTION: has a real-world side effect.)"""
    return {"ticket_id": f"TK-{claim_id}"}


# --- registry + prompt rendering -------------------------------------------

tools = {
    "get_claim_details": get_claim_details,
    "find_claims": find_claims,
    "get_assigned_person": get_assigned_person,
    "transfer_call": transfer_call,
    "raise_a_ticket_no_assigned": raise_a_ticket_no_assigned,
}


def render_tool_descriptions() -> str:
    """Render the tool contract into the prompt so the model can see the tools it may select.
    (A tool the model can't see is a tool it can't pick.)"""
    lines = ["You may use ONLY these tools:"]
    for name, fn in tools.items():
        desc = " ".join((fn.__doc__ or "").split())
        lines.append(f"- {name}: {desc}")
    return "\n".join(lines) + "\n"
