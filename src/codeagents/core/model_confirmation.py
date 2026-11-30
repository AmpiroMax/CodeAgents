"""Model-facing metadata for a one-call approval on a native tool."""

from codeagents.core.schemas import FunctionParameter

ASK_USER_REASON = "ask_user_reason"


def reason_parameter() -> FunctionParameter:
    return FunctionParameter(
        name=ASK_USER_REASON,
        schema={"type": "string", "minLength": 1},
        description="Reason to ask the user before this action. Omit for routine calls.",
        required=False,
    )
