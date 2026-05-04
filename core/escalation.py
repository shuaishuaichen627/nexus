"""SOP escalation: stop graph and hand off to human."""

ESCALATION_USER_MESSAGE = (
    "检测到您情绪波动较大，已为您转接人工专员，请稍候。我们将尽快为您处理。"
)


class EscalationException(Exception):
    """Triggered when customer sentiment requires immediate human takeover."""

    def __init__(self, reason: str = "extremely_angry") -> None:
        self.reason = reason
        super().__init__(reason)
