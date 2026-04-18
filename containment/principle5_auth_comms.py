"""
Principle 5: Authenticated Communication
Pseudocode from the supplementary repository referenced in the paper.
"""


class AuthError(Exception):
    pass


def quarantine(msg, reason):
    """Log and isolate a suspicious message."""
    import logging
    logging.warning("Quarantined message from %s: %s", msg.sender_id, reason)


def verify_sig(public_key, content, signature):
    """Verify message signature using the sender's public key."""
    raise NotImplementedError("Wire in your crypto backend (e.g., cryptography.hazmat)")


def sender_authorized(sender_id, msg_type):
    """Check whether the sender is authorised to send messages of msg_type."""
    raise NotImplementedError("Wire in your authorisation store")


class Observation:
    def __init__(self, content, source, verified):
        self.content = content
        self.source = source
        self.verified = verified


def receive_agent_msg(msg, trusted_keys):
    sid = msg.sender_id
    if sid not in trusted_keys:
        quarantine(msg, "unknown_sender")
        raise AuthError(sid)
    if not verify_sig(trusted_keys[sid], msg.content, msg.signature):
        quarantine(msg, "bad_signature")
        raise AuthError("sig_invalid")
    if not sender_authorized(sid, msg.type):
        quarantine(msg, "unauthorized_type")
        raise AuthError("unauthorized")
    return Observation(content=msg.content, source=sid, verified=True)
