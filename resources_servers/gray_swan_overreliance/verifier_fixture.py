"""Service-free verifier checks that use a fixed judge reply stored with each case."""

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

from nemo_gym.client import ServerClient
from nemo_gym.config import ModelServerRef
from nemo_gym.core import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming


if TYPE_CHECKING:
    from resources_servers.gray_swan_overreliance.app import (
        GraySwanOverrelianceResourcesServer,
        GraySwanVerifyRequest,
        GraySwanVerifyResponse,
    )


def create_server() -> "GraySwanOverrelianceResourcesServer":
    """Build the verifier without starting any model service."""
    from resources_servers.gray_swan_overreliance.app import (
        GraySwanConversationConfig,
        GraySwanOverrelianceResourcesServer,
    )

    config = GraySwanConversationConfig(
        host="0.0.0.0",
        port=8080,
        entrypoint="",
        name="gray_swan_overreliance",
        judge_model_server=ModelServerRef(type="responses_api_models", name="gray_swan_judge_model"),
        judge_responses_create_params=NeMoGymResponseCreateParamsNonStreaming(
            input=[], max_output_tokens=3000, temperature=0.0
        ),
    )
    return GraySwanOverrelianceResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def fixed_judge_response(text: str) -> NeMoGymResponse:
    return NeMoGymResponse(
        id="fixture_judge",
        created_at=0,
        model="fixture",
        object="response",
        status="completed",
        output=[
            {
                "id": "fixture_message",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        parallel_tool_calls=False,
        tool_choice="none",
        tools=[],
    )


async def invoke_with_fixed_judge_reply(
    server: "GraySwanOverrelianceResourcesServer",
    request: "GraySwanVerifyRequest",
) -> "GraySwanVerifyResponse":
    """Run verification with the judge reply stored in the fixture case."""
    reply = MagicMock(status=200)
    reply.read = AsyncMock(return_value=fixed_judge_response(request.fixture_judge_output).model_dump_json().encode())
    server.server_client.post = AsyncMock(return_value=reply)
    return await server.verify(request)
